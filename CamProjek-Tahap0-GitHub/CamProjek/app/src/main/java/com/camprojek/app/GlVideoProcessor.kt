package com.camprojek.app

import android.graphics.SurfaceTexture
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.os.Handler
import android.os.HandlerThread
import android.view.Surface
import androidx.camera.core.CameraEffect
import androidx.camera.core.SurfaceOutput
import androidx.camera.core.SurfaceProcessor
import androidx.camera.core.SurfaceRequest
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.Executor

/**
 * Pipeline OpenGL (Tahap 3, langkah 1).
 * Frame dari kamera masuk sebagai tekstur eksternal, diberi warna (iPhone / Log) di shader,
 * lalu digambar ke preview dan ke perekam video.
 */
class GlVideoProcessor : SurfaceProcessor, SurfaceTexture.OnFrameAvailableListener {

    companion object {
        const val MODE_OFF = 0
        const val MODE_IPHONE = 1
        const val MODE_LOG = 2

        private const val EGL_RECORDABLE_ANDROID = 0x3142

        private const val VERTEX_SHADER = """
            attribute vec4 aPosition;
            attribute vec4 aTexCoord;
            uniform mat4 uTexMatrix;
            varying vec2 vTexCoord;
            void main() {
                gl_Position = aPosition;
                vTexCoord = (uTexMatrix * aTexCoord).xy;
            }
        """

        private const val FRAGMENT_SHADER = """
            #extension GL_OES_EGL_image_external : require
            precision highp float;
            varying vec2 vTexCoord;
            uniform samplerExternalOES sTex;
            uniform int uMode;

            float tone(float x) {
                float inv = 1.0 - x;
                float y = x + 0.60 * x * inv * inv * inv;
                float s = y * y * (3.0 - 2.0 * y);
                return y + 0.28 * (s - y);
            }

            void main() {
                vec3 c = texture2D(sTex, vTexCoord).rgb;
                if (uMode == 1) {
                    // iPhone: kurva nada yang sama dengan mode foto + vibrance ringan
                    c = vec3(tone(c.r), tone(c.g), tone(c.b));
                    float l = dot(c, vec3(0.299, 0.587, 0.114));
                    float sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
                    float boost = 1.02 + 0.28 * (1.0 - sat);
                    c = vec3(l) + (c - vec3(l)) * boost;
                } else if (uMode == 2) {
                    // Log: kurva datar pada kecerahan saja, warna dijaga (tidak digeser per kanal)
                    float y = dot(c, vec3(0.299, 0.587, 0.114));
                    float soft = y < 0.8 ? y : 0.8 + (y - 0.8) * 0.6;
                    float outY = 0.07 + 0.86 * soft;
                    c = vec3(outY) + (c - vec3(y)) * 0.80;
                }
                gl_FragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
            }
        """
    }

    @Volatile
    var mode: Int = MODE_IPHONE

    private val thread = HandlerThread("CamProjekGL").apply { start() }
    private val handler = Handler(thread.looper)

    /** Executor untuk CameraX: semua kerja OpenGL berjalan di satu thread ini. */
    val executor: Executor = Executor { command -> handler.post(command) }

    // ---- EGL / GL ----
    private var display: EGLDisplay = EGL14.EGL_NO_DISPLAY
    private var context: EGLContext = EGL14.EGL_NO_CONTEXT
    private var config: EGLConfig? = null
    private var pbuffer: EGLSurface = EGL14.EGL_NO_SURFACE
    private var glReady = false
    private var program = 0
    private var locPosition = 0
    private var locTexCoord = 0
    private var locTexMatrix = 0
    private var locTex = 0
    private var locMode = 0
    private var oesTexture = 0

    private val vertexBuffer: FloatBuffer = floatBuffer(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f))
    private val texBuffer: FloatBuffer = floatBuffer(floatArrayOf(0f, 0f, 1f, 0f, 0f, 1f, 1f, 1f))

    // ---- input / output ----
    private var inputTexture: SurfaceTexture? = null
    private var inputSurface: Surface? = null
    private val outputs = LinkedHashMap<SurfaceOutput, EGLSurface>()
    private val texMatrix = FloatArray(16)
    private val outMatrix = FloatArray(16)

    private fun floatBuffer(data: FloatArray): FloatBuffer {
        val fb = ByteBuffer.allocateDirect(data.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
        fb.put(data)
        fb.position(0)
        return fb
    }

    // ------------------------------------------------------------------
    // CameraX SurfaceProcessor
    // ------------------------------------------------------------------

    override fun onInputSurface(request: SurfaceRequest) {
        handler.post {
            if (!ensureGl()) {
                request.willNotProvideSurface()
                return@post
            }
            releaseInput(null)
            makeCurrent(pbuffer)

            val size = request.resolution
            val st = SurfaceTexture(oesTexture)
            st.setDefaultBufferSize(size.width, size.height)
            val surface = Surface(st)
            inputTexture = st
            inputSurface = surface
            st.setOnFrameAvailableListener(this, handler)

            request.provideSurface(surface, executor) {
                releaseInput(surface)
            }
        }
    }

    override fun onOutputSurface(surfaceOutput: SurfaceOutput) {
        handler.post {
            if (!ensureGl()) {
                surfaceOutput.close()
                return@post
            }
            val surface = surfaceOutput.getSurface(executor) { event ->
                if (event.eventCode == SurfaceOutput.Event.EVENT_REQUEST_CLOSE) {
                    removeOutput(surfaceOutput)
                }
            }
            val eglSurface = EGL14.eglCreateWindowSurface(
                display, config, surface, intArrayOf(EGL14.EGL_NONE), 0
            )
            if (eglSurface == null || eglSurface == EGL14.EGL_NO_SURFACE) {
                surfaceOutput.close()
                return@post
            }
            outputs[surfaceOutput] = eglSurface
        }
    }

    override fun onFrameAvailable(surfaceTexture: SurfaceTexture) {
        // Dipanggil di thread GL (handler yang sama)
        try {
            drawFrame()
        } catch (t: Throwable) {
            // satu frame yang gagal tidak boleh menjatuhkan aplikasi
        }
    }

    // ------------------------------------------------------------------
    // Menggambar
    // ------------------------------------------------------------------

    private fun drawFrame() {
        val st = inputTexture ?: return
        if (!glReady) return
        makeCurrent(pbuffer)
        st.updateTexImage()
        st.getTransformMatrix(texMatrix)
        val timestamp = st.timestamp

        for ((output, eglSurface) in outputs.entries.toList()) {
            if (!makeCurrent(eglSurface)) continue
            output.updateTransformMatrix(outMatrix, texMatrix)

            val size = output.size
            GLES20.glViewport(0, 0, size.width, size.height)
            GLES20.glUseProgram(program)

            GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexture)
            GLES20.glUniform1i(locTex, 0)
            GLES20.glUniform1i(locMode, mode)
            GLES20.glUniformMatrix4fv(locTexMatrix, 1, false, outMatrix, 0)

            GLES20.glEnableVertexAttribArray(locPosition)
            GLES20.glVertexAttribPointer(locPosition, 2, GLES20.GL_FLOAT, false, 0, vertexBuffer)
            GLES20.glEnableVertexAttribArray(locTexCoord)
            GLES20.glVertexAttribPointer(locTexCoord, 2, GLES20.GL_FLOAT, false, 0, texBuffer)

            GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)

            GLES20.glDisableVertexAttribArray(locPosition)
            GLES20.glDisableVertexAttribArray(locTexCoord)

            EGLExt.eglPresentationTimeANDROID(display, eglSurface, timestamp)
            EGL14.eglSwapBuffers(display, eglSurface)
        }
    }

    // ------------------------------------------------------------------
    // EGL
    // ------------------------------------------------------------------

    private fun makeCurrent(surface: EGLSurface): Boolean =
        EGL14.eglMakeCurrent(display, surface, surface, context)

    private fun ensureGl(): Boolean {
        if (glReady) return true
        try {
            display = EGL14.eglGetDisplay(EGL14.EGL_DEFAULT_DISPLAY)
            val version = IntArray(2)
            if (!EGL14.eglInitialize(display, version, 0, version, 1)) return false

            val attribs = intArrayOf(
                EGL14.EGL_RED_SIZE, 8,
                EGL14.EGL_GREEN_SIZE, 8,
                EGL14.EGL_BLUE_SIZE, 8,
                EGL14.EGL_ALPHA_SIZE, 8,
                EGL14.EGL_RENDERABLE_TYPE, EGL14.EGL_OPENGL_ES2_BIT,
                EGL_RECORDABLE_ANDROID, 1,
                EGL14.EGL_NONE
            )
            val configs = arrayOfNulls<EGLConfig>(1)
            val count = IntArray(1)
            EGL14.eglChooseConfig(display, attribs, 0, configs, 0, 1, count, 0)
            config = configs[0] ?: return false

            context = EGL14.eglCreateContext(
                display, config, EGL14.EGL_NO_CONTEXT,
                intArrayOf(EGL14.EGL_CONTEXT_CLIENT_VERSION, 2, EGL14.EGL_NONE), 0
            )
            pbuffer = EGL14.eglCreatePbufferSurface(
                display, config,
                intArrayOf(EGL14.EGL_WIDTH, 1, EGL14.EGL_HEIGHT, 1, EGL14.EGL_NONE), 0
            )
            if (!makeCurrent(pbuffer)) return false

            program = buildProgram(VERTEX_SHADER, FRAGMENT_SHADER)
            if (program == 0) return false
            locPosition = GLES20.glGetAttribLocation(program, "aPosition")
            locTexCoord = GLES20.glGetAttribLocation(program, "aTexCoord")
            locTexMatrix = GLES20.glGetUniformLocation(program, "uTexMatrix")
            locTex = GLES20.glGetUniformLocation(program, "sTex")
            locMode = GLES20.glGetUniformLocation(program, "uMode")

            val tex = IntArray(1)
            GLES20.glGenTextures(1, tex, 0)
            oesTexture = tex[0]
            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexture)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)

            glReady = true
            return true
        } catch (t: Throwable) {
            return false
        }
    }

    private fun buildProgram(vertex: String, fragment: String): Int {
        val vs = compile(GLES20.GL_VERTEX_SHADER, vertex)
        val fs = compile(GLES20.GL_FRAGMENT_SHADER, fragment)
        if (vs == 0 || fs == 0) return 0
        val prog = GLES20.glCreateProgram()
        GLES20.glAttachShader(prog, vs)
        GLES20.glAttachShader(prog, fs)
        GLES20.glLinkProgram(prog)
        val status = IntArray(1)
        GLES20.glGetProgramiv(prog, GLES20.GL_LINK_STATUS, status, 0)
        if (status[0] == 0) {
            GLES20.glDeleteProgram(prog)
            return 0
        }
        return prog
    }

    private fun compile(type: Int, source: String): Int {
        val shader = GLES20.glCreateShader(type)
        GLES20.glShaderSource(shader, source)
        GLES20.glCompileShader(shader)
        val status = IntArray(1)
        GLES20.glGetShaderiv(shader, GLES20.GL_COMPILE_STATUS, status, 0)
        if (status[0] == 0) {
            GLES20.glDeleteShader(shader)
            return 0
        }
        return shader
    }

    // ------------------------------------------------------------------
    // Pelepasan sumber daya
    // ------------------------------------------------------------------

    private fun removeOutput(output: SurfaceOutput) {
        handler.post {
            val eglSurface = outputs.remove(output)
            if (eglSurface != null && display != EGL14.EGL_NO_DISPLAY) {
                EGL14.eglMakeCurrent(display, pbuffer, pbuffer, context)
                EGL14.eglDestroySurface(display, eglSurface)
            }
            output.close()
        }
    }

    /** Lepas input; bila [only] diisi, hanya jika itu masih input aktif. */
    private fun releaseInput(only: Surface?) {
        if (only != null && inputSurface !== only) {
            only.release()
            return
        }
        inputTexture?.setOnFrameAvailableListener(null)
        inputSurface?.release()
        inputTexture?.release()
        inputSurface = null
        inputTexture = null
    }

    fun release() {
        handler.post {
            releaseInput(null)
            for ((output, eglSurface) in outputs.entries.toList()) {
                EGL14.eglDestroySurface(display, eglSurface)
                output.close()
            }
            outputs.clear()
            if (display != EGL14.EGL_NO_DISPLAY) {
                EGL14.eglMakeCurrent(
                    display, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_SURFACE, EGL14.EGL_NO_CONTEXT
                )
                if (pbuffer != EGL14.EGL_NO_SURFACE) EGL14.eglDestroySurface(display, pbuffer)
                if (context != EGL14.EGL_NO_CONTEXT) EGL14.eglDestroyContext(display, context)
                EGL14.eglTerminate(display)
            }
            glReady = false
            thread.quitSafely()
        }
    }
}

/** Efek CameraX yang memasang [GlVideoProcessor] ke preview dan video. */
class GlVideoEffect(
    processor: GlVideoProcessor,
    onError: (Throwable) -> Unit
) : CameraEffect(
    CameraEffect.PREVIEW or CameraEffect.VIDEO_CAPTURE,
    processor.executor,
    processor,
    { error -> onError(error) }
)
