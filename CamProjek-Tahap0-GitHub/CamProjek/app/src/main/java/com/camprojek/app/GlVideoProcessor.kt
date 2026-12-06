package com.camprojek.app

import android.graphics.Bitmap
import android.graphics.SurfaceTexture
import android.opengl.EGL14
import android.opengl.EGLConfig
import android.opengl.EGLContext
import android.opengl.EGLDisplay
import android.opengl.EGLExt
import android.opengl.EGLSurface
import android.opengl.GLES11Ext
import android.opengl.GLES20
import android.opengl.Matrix
import android.os.Handler
import android.os.HandlerThread
import android.view.Surface
import androidx.camera.core.CameraEffect
import androidx.camera.core.SurfaceOutput
import androidx.camera.core.SurfaceProcessor
import androidx.camera.core.SurfaceRequest
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.segmentation.Segmentation
import com.google.mlkit.vision.segmentation.SegmentationMask
import com.google.mlkit.vision.segmentation.Segmenter
import com.google.mlkit.vision.segmentation.selfie.SelfieSegmenterOptions
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.Executor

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

/** Menyalin tekstur kamera apa adanya (dipakai untuk peta blur dan masker). */
private const val COPY_FRAGMENT = """
#extension GL_OES_EGL_image_external : require
precision mediump float;
varying vec2 vTexCoord;
uniform samplerExternalOES sTex;
void main() {
    gl_FragColor = vec4(texture2D(sTex, vTexCoord).rgb, 1.0);
}
"""

/** Blur gaussian terpisah (satu arah per putaran). */
private const val BLUR_FRAGMENT = """
precision mediump float;
varying vec2 vTexCoord;
uniform sampler2D sTex2D;
uniform vec2 uDir;
void main() {
    vec3 sum = texture2D(sTex2D, vTexCoord).rgb * 0.2270270270;
    sum += (texture2D(sTex2D, vTexCoord + uDir * 1.3846153846).rgb
          + texture2D(sTex2D, vTexCoord - uDir * 1.3846153846).rgb) * 0.3162162162;
    sum += (texture2D(sTex2D, vTexCoord + uDir * 3.2307692308).rgb
          + texture2D(sTex2D, vTexCoord - uDir * 3.2307692308).rgb) * 0.0702702703;
    gl_FragColor = vec4(sum, 1.0);
}
"""

private const val MAIN_FRAGMENT = """
#extension GL_OES_EGL_image_external : require
precision highp float;
varying vec2 vTexCoord;
uniform samplerExternalOES sTex;
uniform sampler2D uBlur;
uniform sampler2D uMask;
uniform mat4 uMaskInv;
uniform int uMode;
uniform int uCine;

float tone(float x) {
    float inv = 1.0 - x;
    float y = x + 0.60 * x * inv * inv * inv;
    float s = y * y * (3.0 - 2.0 * y);
    return y + 0.28 * (s - y);
}

void main() {
    vec3 c = texture2D(sTex, vTexCoord).rgb;

    if (uCine > 0) {
        vec2 f = (uMaskInv * vec4(vTexCoord, 0.0, 1.0)).xy;
        float m = texture2D(uMask, vec2(f.x, 1.0 - f.y)).r;
        m = smoothstep(0.30, 0.70, m);
        if (uCine == 2) {
            gl_FragColor = vec4(vec3(m), 1.0);
            return;
        }
        vec3 bg = texture2D(uBlur, vTexCoord).rgb;
        c = mix(bg, c, m);
    }

    if (uMode == 1) {
        c = vec3(tone(c.r), tone(c.g), tone(c.b));
        float l = dot(c, vec3(0.299, 0.587, 0.114));
        float sat = max(c.r, max(c.g, c.b)) - min(c.r, min(c.g, c.b));
        float boost = 1.02 + 0.28 * (1.0 - sat);
        c = vec3(l) + (c - vec3(l)) * boost;
    } else if (uMode == 2) {
        float y = dot(c, vec3(0.299, 0.587, 0.114));
        float soft = y < 0.8 ? y : 0.8 + (y - 0.8) * 0.6;
        float outY = 0.07 + 0.86 * soft;
        c = vec3(outY) + (c - vec3(y)) * 0.80;
    }
    gl_FragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}
"""

private fun compileShader(type: Int, source: String): Int {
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

private fun buildProgram(vertex: String, fragment: String): Int {
    val vs = compileShader(GLES20.GL_VERTEX_SHADER, vertex)
    val fs = compileShader(GLES20.GL_FRAGMENT_SHADER, fragment)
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

private class Prog(vertex: String, fragment: String) {
    val id = buildProgram(vertex, fragment)
    val aPos = GLES20.glGetAttribLocation(id, "aPosition")
    val aTex = GLES20.glGetAttribLocation(id, "aTexCoord")
    val uTexMatrix = GLES20.glGetUniformLocation(id, "uTexMatrix")
    fun u(name: String): Int = GLES20.glGetUniformLocation(id, name)
}

private class Fbo(val fbo: Int, val tex: Int, val w: Int, val h: Int)

private fun createFbo(w: Int, h: Int): Fbo {
    val t = IntArray(1)
    GLES20.glGenTextures(1, t, 0)
    GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, t[0])
    GLES20.glTexImage2D(
        GLES20.GL_TEXTURE_2D, 0, GLES20.GL_RGBA, w, h, 0,
        GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, null
    )
    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
    GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
    val f = IntArray(1)
    GLES20.glGenFramebuffers(1, f, 0)
    GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, f[0])
    GLES20.glFramebufferTexture2D(
        GLES20.GL_FRAMEBUFFER, GLES20.GL_COLOR_ATTACHMENT0, GLES20.GL_TEXTURE_2D, t[0], 0
    )
    GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
    return Fbo(f[0], t[0], w, h)
}

private fun deleteFbo(f: Fbo?) {
    if (f == null) return
    GLES20.glDeleteFramebuffers(1, intArrayOf(f.fbo), 0)
    GLES20.glDeleteTextures(1, intArrayOf(f.tex), 0)
}

/**
 * Pipeline OpenGL (Tahap 3).
 * Langkah 1: warna iPhone / Log di shader.
 * Langkah 2: mode cinematic, yaitu blur latar belakang memakai masker orang dari ML Kit.
 */
class GlVideoProcessor : SurfaceProcessor, SurfaceTexture.OnFrameAvailableListener {

    companion object {
        const val MODE_OFF = 0
        const val MODE_IPHONE = 1
        const val MODE_LOG = 2

        private const val EGL_RECORDABLE_ANDROID = 0x3142
        private const val MASK_SIZE = 256
    }

    @Volatile
    var mode: Int = MODE_IPHONE

    /** Blur latar belakang (cinematic). */
    @Volatile
    var cinematic: Boolean = false

    /** Tampilkan masker orang (hitam putih) untuk keperluan pengecekan. */
    @Volatile
    var debugMask: Boolean = false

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
    private var oesTexture = 0

    private var progMain: Prog? = null
    private var progCopy: Prog? = null
    private var progBlur: Prog? = null
    private var locMainTex = 0
    private var locMainBlur = 0
    private var locMainMask = 0
    private var locMainMaskInv = 0
    private var locMainMode = 0
    private var locMainCine = 0
    private var locCopyTex = 0
    private var locBlurTex = 0
    private var locBlurDir = 0

    private val vertexBuffer: FloatBuffer =
        floatBuffer(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f))
    private val texBuffer: FloatBuffer =
        floatBuffer(floatArrayOf(0f, 0f, 1f, 0f, 0f, 1f, 1f, 1f))
    private val texBufferFlipped: FloatBuffer =
        floatBuffer(floatArrayOf(0f, 1f, 1f, 1f, 0f, 0f, 1f, 0f))

    // ---- cinematic ----
    private var smallA: Fbo? = null
    private var smallB: Fbo? = null
    private var maskFbo: Fbo? = null
    private var maskTex = 0
    private var segmenter: Segmenter? = null
    private var segBusy = false
    private var segBitmap: Bitmap? = null
    private var pixelBuffer: ByteBuffer? = null
    private var maskSmooth = FloatArray(0)
    private val identity = FloatArray(16).also { Matrix.setIdentityM(it, 0) }
    private val maskInv = FloatArray(16)

    // ---- input / output ----
    private var inputTexture: SurfaceTexture? = null
    private var inputSurface: Surface? = null
    private val outputs = LinkedHashMap<SurfaceOutput, EGLSurface>()
    private val texMatrix = FloatArray(16)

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
            deleteFbo(smallA)
            deleteFbo(smallB)
            val sw = maxOf(64, size.width / 4)
            val sh = maxOf(64, size.height / 4)
            smallA = createFbo(sw, sh)
            smallB = createFbo(sw, sh)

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
        try {
            drawFrame()
        } catch (t: Throwable) {
            // satu frame yang gagal tidak boleh menjatuhkan aplikasi
        }
    }

    // ------------------------------------------------------------------
    // Menggambar
    // ------------------------------------------------------------------

    private fun drawQuad(p: Prog, flipped: Boolean) {
        GLES20.glEnableVertexAttribArray(p.aPos)
        GLES20.glVertexAttribPointer(p.aPos, 2, GLES20.GL_FLOAT, false, 0, vertexBuffer)
        GLES20.glEnableVertexAttribArray(p.aTex)
        GLES20.glVertexAttribPointer(
            p.aTex, 2, GLES20.GL_FLOAT, false, 0, if (flipped) texBufferFlipped else texBuffer
        )
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP, 0, 4)
        GLES20.glDisableVertexAttribArray(p.aPos)
        GLES20.glDisableVertexAttribArray(p.aTex)
    }

    private fun bindOes(unit: Int) {
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0 + unit)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexture)
    }

    private fun bind2d(unit: Int, tex: Int) {
        GLES20.glActiveTexture(GLES20.GL_TEXTURE0 + unit)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, tex)
    }

    /** Menghasilkan peta blur (versi kecil yang di-blur) dan masker orang untuk frame ini. */
    private fun renderCinematicMaps(previewMatrix: FloatArray) {
        val copy = progCopy ?: return
        val blur = progBlur ?: return
        val a = smallA ?: return
        val b = smallB ?: return

        // 1) Frame kecil dari kamera (ruang tekstur mentah)
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, a.fbo)
        GLES20.glViewport(0, 0, a.w, a.h)
        GLES20.glUseProgram(copy.id)
        bindOes(0)
        GLES20.glUniform1i(locCopyTex, 0)
        GLES20.glUniformMatrix4fv(copy.uTexMatrix, 1, false, identity, 0)
        drawQuad(copy, false)

        // 2) Blur dua kali (mendatar lalu menegak)
        GLES20.glUseProgram(blur.id)
        GLES20.glUniformMatrix4fv(blur.uTexMatrix, 1, false, identity, 0)
        GLES20.glUniform1i(locBlurTex, 0)
        val scale = 2.0f
        for (i in 0 until 2) {
            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, b.fbo)
            GLES20.glViewport(0, 0, b.w, b.h)
            bind2d(0, a.tex)
            GLES20.glUniform2f(locBlurDir, scale / a.w, 0f)
            drawQuad(blur, false)

            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, a.fbo)
            GLES20.glViewport(0, 0, a.w, a.h)
            bind2d(0, b.tex)
            GLES20.glUniform2f(locBlurDir, 0f, scale / a.h)
            drawQuad(blur, false)
        }

        // 3) Gambar untuk deteksi orang: sama dengan tampilan preview, tegak, ukuran kecil
        if (!segBusy) {
            val m = maskFbo
            val bmp = segBitmap
            val px = pixelBuffer
            if (m != null && bmp != null && px != null) {
                GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, m.fbo)
                GLES20.glViewport(0, 0, m.w, m.h)
                GLES20.glUseProgram(copy.id)
                bindOes(0)
                GLES20.glUniform1i(locCopyTex, 0)
                GLES20.glUniformMatrix4fv(copy.uTexMatrix, 1, false, previewMatrix, 0)
                drawQuad(copy, true)
                px.rewind()
                GLES20.glReadPixels(
                    0, 0, m.w, m.h, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, px
                )
                px.rewind()
                bmp.copyPixelsFromBuffer(px)
                submitSegmentation(bmp)
            }
        }

        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
        Matrix.invertM(maskInv, 0, previewMatrix, 0)
    }

    private fun submitSegmentation(bitmap: Bitmap) {
        var seg = segmenter
        if (seg == null) {
            val options = SelfieSegmenterOptions.Builder()
                .setDetectorMode(SelfieSegmenterOptions.STREAM_MODE)
                .enableRawSizeMask()
                .build()
            seg = Segmentation.getClient(options)
            segmenter = seg
        }
        segBusy = true
        seg.process(InputImage.fromBitmap(bitmap, 0))
            .addOnSuccessListener(executor) { mask -> handleMask(mask) }
            .addOnFailureListener(executor) { segBusy = false }
    }

    private fun handleMask(mask: SegmentationMask) {
        try {
            val w = mask.width
            val h = mask.height
            val n = w * h
            val buf = mask.buffer
            buf.rewind()
            if (maskSmooth.size != n) maskSmooth = FloatArray(n) { 1f }
            val out = ByteBuffer.allocateDirect(n)
            for (i in 0 until n) {
                val v = buf.getFloat()
                val s = maskSmooth[i] * 0.4f + v * 0.6f
                maskSmooth[i] = s
                out.put((s.coerceIn(0f, 1f) * 255f).toInt().toByte())
            }
            out.rewind()
            makeCurrent(pbuffer)
            GLES20.glActiveTexture(GLES20.GL_TEXTURE2)
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, maskTex)
            GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1)
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D, 0, GLES20.GL_LUMINANCE, w, h, 0,
                GLES20.GL_LUMINANCE, GLES20.GL_UNSIGNED_BYTE, out
            )
        } catch (t: Throwable) {
            // lewati masker ini
        } finally {
            segBusy = false
        }
    }

    private fun drawFrame() {
        val st = inputTexture ?: return
        if (!glReady) return
        val main = progMain ?: return
        makeCurrent(pbuffer)
        st.updateTexImage()
        st.getTransformMatrix(texMatrix)
        val timestamp = st.timestamp

        val list = outputs.entries.toList()
        val matrices = ArrayList<FloatArray>(list.size)
        var previewMatrix: FloatArray? = null
        for (entry in list) {
            val m = FloatArray(16)
            entry.key.updateTransformMatrix(m, texMatrix)
            matrices.add(m)
            if ((entry.key.targets and CameraEffect.PREVIEW) != 0) previewMatrix = m
        }

        val useCine = cinematic && previewMatrix != null && smallA != null
        if (useCine) renderCinematicMaps(previewMatrix!!)
        val cineMode = if (!useCine) 0 else if (debugMask) 2 else 1

        for ((index, entry) in list.withIndex()) {
            val output = entry.key
            val eglSurface = entry.value
            if (!makeCurrent(eglSurface)) continue

            GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
            val size = output.size
            GLES20.glViewport(0, 0, size.width, size.height)
            GLES20.glUseProgram(main.id)

            bindOes(0)
            GLES20.glUniform1i(locMainTex, 0)
            bind2d(1, smallA?.tex ?: 0)
            GLES20.glUniform1i(locMainBlur, 1)
            bind2d(2, maskTex)
            GLES20.glUniform1i(locMainMask, 2)
            GLES20.glUniformMatrix4fv(locMainMaskInv, 1, false, maskInv, 0)
            GLES20.glUniform1i(locMainMode, mode)
            GLES20.glUniform1i(locMainCine, cineMode)
            GLES20.glUniformMatrix4fv(main.uTexMatrix, 1, false, matrices[index], 0)

            drawQuad(main, false)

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

            val main = Prog(VERTEX_SHADER, MAIN_FRAGMENT)
            val copy = Prog(VERTEX_SHADER, COPY_FRAGMENT)
            val blur = Prog(VERTEX_SHADER, BLUR_FRAGMENT)
            if (main.id == 0 || copy.id == 0 || blur.id == 0) return false
            progMain = main
            progCopy = copy
            progBlur = blur
            locMainTex = main.u("sTex")
            locMainBlur = main.u("uBlur")
            locMainMask = main.u("uMask")
            locMainMaskInv = main.u("uMaskInv")
            locMainMode = main.u("uMode")
            locMainCine = main.u("uCine")
            locCopyTex = copy.u("sTex")
            locBlurTex = blur.u("sTex2D")
            locBlurDir = blur.u("uDir")

            val tex = IntArray(1)
            GLES20.glGenTextures(1, tex, 0)
            oesTexture = tex[0]
            GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTexture)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)

            // Masker awal: semua dianggap orang (tidak ada blur sampai masker pertama datang)
            val mt = IntArray(1)
            GLES20.glGenTextures(1, mt, 0)
            maskTex = mt[0]
            GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, maskTex)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
            GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
            val init = ByteBuffer.allocateDirect(MASK_SIZE * MASK_SIZE)
            for (i in 0 until MASK_SIZE * MASK_SIZE) init.put(255.toByte())
            init.rewind()
            GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1)
            GLES20.glTexImage2D(
                GLES20.GL_TEXTURE_2D, 0, GLES20.GL_LUMINANCE, MASK_SIZE, MASK_SIZE, 0,
                GLES20.GL_LUMINANCE, GLES20.GL_UNSIGNED_BYTE, init
            )

            maskFbo = createFbo(MASK_SIZE, MASK_SIZE)
            segBitmap = Bitmap.createBitmap(MASK_SIZE, MASK_SIZE, Bitmap.Config.ARGB_8888)
            pixelBuffer = ByteBuffer.allocateDirect(MASK_SIZE * MASK_SIZE * 4)
                .order(ByteOrder.nativeOrder())

            glReady = true
            return true
        } catch (t: Throwable) {
            return false
        }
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
            segmenter?.close()
            segmenter = null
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
