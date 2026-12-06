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
import com.google.mlkit.vision.segmentation.subject.SubjectSegmentation
import com.google.mlkit.vision.segmentation.subject.SubjectSegmenter
import com.google.mlkit.vision.segmentation.subject.SubjectSegmenterOptions
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.Executor
import kotlin.math.abs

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

/** Menyalin tekstur kamera apa adanya. */
private const val COPY_FRAGMENT = """
#extension GL_OES_EGL_image_external : require
precision mediump float;
varying vec2 vTexCoord;
uniform samplerExternalOES sTex;
void main() {
    gl_FragColor = vec4(texture2D(sTex, vTexCoord).rgb, 1.0);
}
"""

/**
 * Menghaluskan masker kasar (256x256) mengikuti tepi gambar asli:
 * rata-rata masker di sekitar, diberi bobot berdasarkan kemiripan warna (joint bilateral).
 */
private const val REFINE_FRAGMENT = """
precision highp float;
varying vec2 vTexCoord;
uniform sampler2D uImg;
uniform sampler2D uMask;
uniform mat4 uMaskInv;
uniform vec2 uTexel;
void main() {
    vec3 c0 = texture2D(uImg, vTexCoord).rgb;
    float sumW = 0.0;
    float sumM = 0.0;
    for (int j = -3; j <= 3; j++) {
        for (int i = -3; i <= 3; i++) {
            vec2 t = vTexCoord + vec2(float(i), float(j)) * uTexel * 2.0;
            vec3 c = texture2D(uImg, t).rgb;
            vec2 f = (uMaskInv * vec4(t, 0.0, 1.0)).xy;
            float m = texture2D(uMask, vec2(f.x, 1.0 - f.y)).r;
            vec3 d = c - c0;
            float w = exp(-dot(d, d) * 40.0) * exp(-float(i * i + j * j) * 0.06);
            sumW += w;
            sumM += w * m;
        }
    }
    float m = sumM / max(sumW, 0.0001);
    gl_FragColor = vec4(m, m, m, 1.0);
}
"""

/** Menyiapkan latar tanpa warna orang: warna dikali (1 - masker), alpha = (1 - masker). */
private const val PREMULT_FRAGMENT = """
precision mediump float;
varying vec2 vTexCoord;
uniform sampler2D uImg;
uniform sampler2D uMaskR;
uniform float uStrength;
void main() {
    float m = smoothstep(0.30, 0.70, texture2D(uMaskR, vTexCoord).r);
    m = mix(1.0, m, uStrength);
    float bgw = 1.0 - m;
    gl_FragColor = vec4(texture2D(uImg, vTexCoord).rgb * bgw, bgw);
}
"""

/** Blur piringan (bokeh): sampel spiral sudut emas, rata-rata semua kanal termasuk alpha. */
private const val SPIRAL_FRAGMENT = """
precision mediump float;
varying vec2 vTexCoord;
uniform sampler2D sTex2D;
uniform vec2 uRadius;
void main() {
    vec4 sum = texture2D(sTex2D, vTexCoord);
    float ang = 0.0;
    for (int i = 1; i <= 24; i++) {
        float r = sqrt(float(i) / 24.0);
        ang += 2.39996323;
        vec2 o = vec2(cos(ang), sin(ang)) * r * uRadius;
        sum += texture2D(sTex2D, vTexCoord + o);
    }
    gl_FragColor = sum / 25.0;
}
"""

/** Blur gaussian terpisah (satu arah per putaran), semua kanal termasuk alpha. */
private const val BLUR_FRAGMENT = """
precision mediump float;
varying vec2 vTexCoord;
uniform sampler2D sTex2D;
uniform vec2 uDir;
void main() {
    vec4 sum = texture2D(sTex2D, vTexCoord) * 0.2270270270;
    sum += (texture2D(sTex2D, vTexCoord + uDir * 1.3846153846)
          + texture2D(sTex2D, vTexCoord - uDir * 1.3846153846)) * 0.3162162162;
    sum += (texture2D(sTex2D, vTexCoord + uDir * 3.2307692308)
          + texture2D(sTex2D, vTexCoord - uDir * 3.2307692308)) * 0.0702702703;
    gl_FragColor = sum;
}
"""

private const val MAIN_FRAGMENT = """
#extension GL_OES_EGL_image_external : require
precision highp float;
varying vec2 vTexCoord;
uniform samplerExternalOES sTex;
uniform sampler2D uBlur;
uniform sampler2D uMaskR;
uniform float uStrength;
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
        float m = smoothstep(0.30, 0.70, texture2D(uMaskR, vTexCoord).r);
        if (uCine == 2) {
            gl_FragColor = vec4(vec3(m), 1.0);
            return;
        }
        m = mix(1.0, m, uStrength);
        vec4 p = texture2D(uBlur, vTexCoord);
        float k = smoothstep(0.02, 0.15, p.a);
        vec3 bg = mix(c, p.rgb / max(p.a, 0.02), k);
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
 * - Warna iPhone / Log di shader.
 * - Cinematic: blur latar belakang. Sumber masker: orang (ML Kit) atau objek yang dikunci (tahan layar).
 * - Tepi masker dihaluskan mengikuti tepi gambar, dan latar diburamkan tanpa warna orang (tanpa halo).
 */
class GlVideoProcessor : SurfaceProcessor, SurfaceTexture.OnFrameAvailableListener {

    companion object {
        const val MODE_OFF = 0
        const val MODE_IPHONE = 1
        const val MODE_LOG = 2

        private const val EGL_RECORDABLE_ANDROID = 0x3142
        private const val MASK_SIZE = 320
    }

    @Volatile
    var mode: Int = MODE_IPHONE

    /** Blur latar belakang (cinematic). */
    @Volatile
    var cinematic: Boolean = false

    /** Tampilkan masker (putih = tajam) untuk pengecekan. */
    @Volatile
    var debugMask: Boolean = false

    /** Tingkat blur 0..1 (seperti bukaan lensa). */
    @Volatile
    var blurStrength: Float = 0.6f

    /** false = mesin cepat (orang saja); true = mesin akurat (orang dan benda, lebih lambat). */
    @Volatile
    var accurate: Boolean = false
        set(value) {
            field = value
            accurateFailures = 0
        }

    /** Pesan singkat untuk ditampilkan ke pengguna (dipanggil dari thread GL). */
    @Volatile
    var onNote: ((String) -> Unit)? = null

    // Objek yang dikunci: koordinat 0..1 pada tampilan preview (v ke bawah). -1 = tidak ada.
    @Volatile
    private var subjectU = -1f
    @Volatile
    private var subjectV = -1f

    fun setSubject(u: Float, v: Float) {
        subjectU = u
        subjectV = v
    }

    fun clearSubject() {
        subjectU = -1f
        subjectV = -1f
    }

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
    private var progRefine: Prog? = null
    private var progPremult: Prog? = null
    private var progBlur: Prog? = null
    private var progSpiral: Prog? = null
    private var locSpiralTex = 0
    private var locSpiralRadius = 0
    private var locMainTex = 0
    private var locMainBlur = 0
    private var locMainMaskR = 0
    private var locMainStrength = 0
    private var locMainMode = 0
    private var locMainCine = 0
    private var locCopyTex = 0
    private var locRefineImg = 0
    private var locRefineMask = 0
    private var locRefineInv = 0
    private var locRefineTexel = 0
    private var locPremultImg = 0
    private var locPremultMask = 0
    private var locPremultStrength = 0
    private var locBlurTex = 0
    private var locBlurDir = 0

    private val vertexBuffer: FloatBuffer =
        floatBuffer(floatArrayOf(-1f, -1f, 1f, -1f, -1f, 1f, 1f, 1f))
    private val texBuffer: FloatBuffer =
        floatBuffer(floatArrayOf(0f, 0f, 1f, 0f, 0f, 1f, 1f, 1f))
    private val texBufferFlipped: FloatBuffer =
        floatBuffer(floatArrayOf(0f, 1f, 1f, 1f, 0f, 0f, 1f, 0f))

    // ---- cinematic ----
    private var fboC: Fbo? = null   // frame kecil dari kamera
    private var fboR: Fbo? = null   // masker yang sudah dihaluskan
    private var fboP1: Fbo? = null  // latar (premult) + hasil blur
    private var fboP2: Fbo? = null
    private var maskFbo: Fbo? = null
    private var maskTex = 0
    private var segmenter: Segmenter? = null
    private var subjectSegmenter: SubjectSegmenter? = null
    @Volatile private var accurateFailures = 0
    private var segBusy = false
    private var segBitmap: Bitmap? = null
    private var pixelBuffer: ByteBuffer? = null
    private var maskSmooth = FloatArray(0)
    private var cineStrength = 1f
    private val identity = FloatArray(16).also { Matrix.setIdentityM(it, 0) }
    private val maskInv = FloatArray(16)

    // ---- objek yang dikunci ----
    private var subjectActive = false
    private var subjectInit = false
    private var initU = -1f
    private var initV = -1f
    private var trackU = 0f
    private var trackV = 0f
    private var refColor = 0
    private var pix = IntArray(0)
    private var visited = ByteArray(0)
    private var queue = IntArray(0)
    private var growSumX = 0L
    private var growSumY = 0L
    private var lastSubject: FloatArray? = null
    private val dx = intArrayOf(1, -1, 0, 0)
    private val dy = intArrayOf(0, 0, 1, -1)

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
            deleteFbo(fboC)
            deleteFbo(fboR)
            deleteFbo(fboP1)
            deleteFbo(fboP2)
            val rw = maxOf(64, size.width / 3)
            val rh = maxOf(64, size.height / 3)
            fboC = createFbo(rw, rh)
            fboR = createFbo(rw, rh)
            fboP1 = createFbo(rw, rh)
            fboP2 = createFbo(rw, rh)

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

    private fun target(f: Fbo) {
        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, f.fbo)
        GLES20.glViewport(0, 0, f.w, f.h)
    }

    private fun gaussPass(src: Fbo, dst: Fbo, horizontal: Boolean, scale: Float) {
        target(dst)
        bind2d(0, src.tex)
        if (horizontal) {
            GLES20.glUniform2f(locBlurDir, scale / src.w, 0f)
        } else {
            GLES20.glUniform2f(locBlurDir, 0f, scale / src.h)
        }
        progBlur?.let { drawQuad(it, false) }
    }

    /** Menyiapkan masker halus dan peta blur latar untuk frame ini. */
    private fun renderCinematicMaps(previewMatrix: FloatArray) {
        val copy = progCopy ?: return
        val refine = progRefine ?: return
        val premult = progPremult ?: return
        val blur = progBlur ?: return
        val spiral = progSpiral ?: return
        val c = fboC ?: return
        val r = fboR ?: return
        val p1 = fboP1 ?: return
        val p2 = fboP2 ?: return
        val strength = blurStrength.coerceIn(0f, 1f)

        Matrix.invertM(maskInv, 0, previewMatrix, 0)

        // 1) Frame kecil dari kamera (ruang tekstur mentah)
        target(c)
        GLES20.glUseProgram(copy.id)
        bindOes(0)
        GLES20.glUniform1i(locCopyTex, 0)
        GLES20.glUniformMatrix4fv(copy.uTexMatrix, 1, false, identity, 0)
        drawQuad(copy, false)

        // 2) Haluskan masker mengikuti tepi gambar
        target(r)
        GLES20.glUseProgram(refine.id)
        bind2d(0, c.tex)
        GLES20.glUniform1i(locRefineImg, 0)
        bind2d(1, maskTex)
        GLES20.glUniform1i(locRefineMask, 1)
        GLES20.glUniformMatrix4fv(locRefineInv, 1, false, maskInv, 0)
        GLES20.glUniform2f(locRefineTexel, 1f / r.w, 1f / r.h)
        GLES20.glUniformMatrix4fv(refine.uTexMatrix, 1, false, identity, 0)
        drawQuad(refine, false)

        // 3) Lembutkan peralihan tajam ke blur (makin kuat blur, makin lebar peralihannya)
        GLES20.glUseProgram(blur.id)
        GLES20.glUniformMatrix4fv(blur.uTexMatrix, 1, false, identity, 0)
        GLES20.glUniform1i(locBlurTex, 0)
        val feather = 0.8f + 2.2f * strength
        gaussPass(r, p2, true, feather)
        gaussPass(p2, r, false, feather)

        // 4) Latar tanpa warna orang
        target(p1)
        GLES20.glUseProgram(premult.id)
        bind2d(0, c.tex)
        GLES20.glUniform1i(locPremultImg, 0)
        bind2d(1, r.tex)
        GLES20.glUniform1i(locPremultMask, 1)
        GLES20.glUniform1f(locPremultStrength, cineStrength)
        GLES20.glUniformMatrix4fv(premult.uTexMatrix, 1, false, identity, 0)
        drawQuad(premult, false)

        // 5) Blur piringan (bokeh), radius mengikuti tingkat blur
        val radiusPx = 3f + 27f * strength
        target(p2)
        GLES20.glUseProgram(spiral.id)
        GLES20.glUniformMatrix4fv(spiral.uTexMatrix, 1, false, identity, 0)
        bind2d(0, p1.tex)
        GLES20.glUniform1i(locSpiralTex, 0)
        GLES20.glUniform2f(locSpiralRadius, radiusPx / p1.w, radiusPx / p1.h)
        drawQuad(spiral, false)

        // 6) Haluskan sisa bintik dari sampel spiral
        GLES20.glUseProgram(blur.id)
        val smooth = 1.0f + radiusPx / 8f
        gaussPass(p2, p1, true, smooth)
        gaussPass(p1, p2, false, smooth)

        // 7) Gambar untuk deteksi: sama dengan tampilan preview, tegak, ukuran kecil
        val usingSubject = subjectActive
        if (usingSubject || !segBusy) {
            val m = maskFbo
            val bmp = segBitmap
            val px = pixelBuffer
            if (m != null && bmp != null && px != null) {
                target(m)
                GLES20.glUseProgram(copy.id)
                bindOes(0)
                GLES20.glUniform1i(locCopyTex, 0)
                GLES20.glUniformMatrix4fv(copy.uTexMatrix, 1, false, previewMatrix, 0)
                drawQuad(copy, true)
                px.rewind()
                GLES20.glReadPixels(0, 0, m.w, m.h, GLES20.GL_RGBA, GLES20.GL_UNSIGNED_BYTE, px)
                px.rewind()
                bmp.copyPixelsFromBuffer(px)
                if (usingSubject) {
                    val values = computeSubjectMask(bmp)
                    if (values != null) applyMask(values, bmp.width, bmp.height, 0.002f)
                } else {
                    submitSegmentation(bmp)
                }
            }
        }

        GLES20.glBindFramebuffer(GLES20.GL_FRAMEBUFFER, 0)
    }

    // ------------------------------------------------------------------
    // Masker orang (ML Kit)
    // ------------------------------------------------------------------

    private fun submitAccurate(bitmap: Bitmap) {
        var s = subjectSegmenter
        if (s == null) {
            val options = SubjectSegmenterOptions.Builder()
                .enableForegroundConfidenceMask()
                .build()
            s = SubjectSegmentation.getClient(options)
            subjectSegmenter = s
        }
        segBusy = true
        val w = bitmap.width
        val h = bitmap.height
        s.process(InputImage.fromBitmap(bitmap, 0))
            .addOnSuccessListener(executor) { result ->
                try {
                    val fb = result.foregroundConfidenceMask
                    if (!subjectActive && fb != null) {
                        fb.rewind()
                        val n = fb.remaining()
                        if (n == w * h) {
                            val values = FloatArray(n)
                            fb.get(values)
                            applyMask(values, w, h, 0.01f)
                            accurateFailures = 0
                        }
                    }
                } catch (t: Throwable) {
                    accurateFailures++
                } finally {
                    segBusy = false
                }
            }
            .addOnFailureListener(executor) {
                accurateFailures++
                if (accurateFailures == 3) {
                    onNote?.invoke("Mesin akurat belum siap (perlu internet sekali untuk mengunduh model), memakai mesin cepat")
                }
                segBusy = false
            }
    }

    private fun submitSegmentation(bitmap: Bitmap) {
        if (accurate && accurateFailures < 3) {
            submitAccurate(bitmap)
            return
        }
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
            if (subjectActive) return
            val w = mask.width
            val h = mask.height
            val n = w * h
            val buf = mask.buffer
            buf.rewind()
            val values = FloatArray(n) { buf.getFloat() }
            applyMask(values, w, h, 0.015f)
        } catch (t: Throwable) {
            // lewati masker ini
        } finally {
            segBusy = false
        }
    }

    /**
     * Menghaluskan masker terhadap waktu, mengunggahnya ke GPU, dan mengatur kekuatan blur:
     * bila tidak ada subjek sama sekali (luas di bawah [minCover]) blur dipudarkan, bukan menutup seluruh layar.
     */
    private fun applyMask(values: FloatArray, w: Int, h: Int, minCover: Float) {
        val n = w * h
        if (maskSmooth.size != n) maskSmooth = values.copyOf()
        val out = ByteBuffer.allocateDirect(n)
        var cover = 0
        for (i in 0 until n) {
            val s = maskSmooth[i] * 0.3f + values[i] * 0.7f
            maskSmooth[i] = s
            if (s > 0.5f) cover++
            out.put((s.coerceIn(0f, 1f) * 255f).toInt().toByte())
        }
        out.rewind()
        makeCurrent(pbuffer)
        GLES20.glActiveTexture(GLES20.GL_TEXTURE1)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, maskTex)
        GLES20.glPixelStorei(GLES20.GL_UNPACK_ALIGNMENT, 1)
        GLES20.glTexImage2D(
            GLES20.GL_TEXTURE_2D, 0, GLES20.GL_LUMINANCE, w, h, 0,
            GLES20.GL_LUMINANCE, GLES20.GL_UNSIGNED_BYTE, out
        )
        val target = if (cover.toFloat() / n > minCover) 1f else 0f
        cineStrength += (target - cineStrength) * 0.3f
    }

    // ------------------------------------------------------------------
    // Masker objek yang dikunci (tumbuh dari titik sentuh berdasarkan warna)
    // ------------------------------------------------------------------

    private fun l1(a: Int, b: Int): Int =
        abs(((a shr 16) and 255) - ((b shr 16) and 255)) +
            abs(((a shr 8) and 255) - ((b shr 8) and 255)) +
            abs((a and 255) - (b and 255))

    private fun grow(sx: Int, sy: Int, w: Int, h: Int, threshold: Int): Int {
        java.util.Arrays.fill(visited, 0.toByte())
        var head = 0
        var tail = 0
        queue[tail++] = sy * w + sx
        visited[sy * w + sx] = 1
        var area = 0
        growSumX = 0L
        growSumY = 0L
        val maxR = 0.30f * w
        val maxR2 = maxR * maxR
        while (head < tail) {
            val p = queue[head++]
            val x = p % w
            val y = p / w
            area++
            growSumX += x
            growSumY += y
            val cp = pix[p]
            for (k in 0 until 4) {
                val nx = x + dx[k]
                val ny = y + dy[k]
                if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue
                val q = ny * w + nx
                if (visited[q].toInt() != 0) continue
                val ddx = nx - sx
                val ddy = ny - sy
                if ((ddx * ddx + ddy * ddy).toFloat() > maxR2) continue
                val cq = pix[q]
                if (l1(cq, refColor) > threshold) continue
                if (l1(cq, cp) > 30) continue
                visited[q] = 1
                queue[tail++] = q
            }
        }
        return area
    }

    private fun computeSubjectMask(bmp: Bitmap): FloatArray? {
        val w = bmp.width
        val h = bmp.height
        val n = w * h
        if (pix.size != n) {
            pix = IntArray(n)
            visited = ByteArray(n)
            queue = IntArray(n)
        }
        bmp.getPixels(pix, 0, w, 0, 0, w, h)

        val su = subjectU
        val sv = subjectV
        if (su < 0f) return null
        if (!subjectInit || su != initU || sv != initV) {
            initU = su
            initV = sv
            trackU = su
            trackV = sv
            val cx = (su * w).toInt().coerceIn(3, w - 4)
            val cy = (sv * h).toInt().coerceIn(3, h - 4)
            var r = 0
            var g = 0
            var b = 0
            for (j in -3..3) {
                for (i in -3..3) {
                    val p = pix[(cy + j) * w + (cx + i)]
                    r += (p shr 16) and 255
                    g += (p shr 8) and 255
                    b += p and 255
                }
            }
            refColor = (0xFF shl 24) or ((r / 49) shl 16) or ((g / 49) shl 8) or (b / 49)
            subjectInit = true
            lastSubject = null
        }

        val maxArea = (n * 0.40f).toInt()
        var seedX = (trackU * w).toInt().coerceIn(0, w - 1)
        var seedY = (trackV * h).toInt().coerceIn(0, h - 1)
        var area = 0
        for (th in intArrayOf(96, 70, 50, 34)) {
            area = grow(seedX, seedY, w, h, th)
            if (area <= maxArea) break
        }
        if (area < 40) {
            // kehilangan jejak: mulai lagi dari titik sentuh awal
            seedX = (initU * w).toInt().coerceIn(0, w - 1)
            seedY = (initV * h).toInt().coerceIn(0, h - 1)
            area = grow(seedX, seedY, w, h, 70)
        }
        if (area < 40) return lastSubject

        // ikuti pergerakan objek
        trackU = trackU * 0.6f + (growSumX.toFloat() / area / w) * 0.4f
        trackV = trackV * 0.6f + (growSumY.toFloat() / area / h) * 0.4f

        var values = FloatArray(n) { if (visited[it].toInt() != 0) 1f else 0f }
        values = boxBlur(values, w, h, 3)
        lastSubject = values
        return values
    }

    private fun boxBlur(src: FloatArray, w: Int, h: Int, radius: Int): FloatArray {
        val tmp = FloatArray(src.size)
        val dst = FloatArray(src.size)
        val size = (2 * radius + 1).toFloat()
        for (y in 0 until h) {
            for (x in 0 until w) {
                var acc = 0f
                for (k in -radius..radius) acc += src[y * w + (x + k).coerceIn(0, w - 1)]
                tmp[y * w + x] = acc / size
            }
        }
        for (y in 0 until h) {
            for (x in 0 until w) {
                var acc = 0f
                for (k in -radius..radius) acc += tmp[(y + k).coerceIn(0, h - 1) * w + x]
                dst[y * w + x] = acc / size
            }
        }
        return dst
    }

    // ------------------------------------------------------------------
    // Frame
    // ------------------------------------------------------------------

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

        val active = subjectU >= 0f
        if (active != subjectActive) {
            subjectActive = active
            subjectInit = false
            maskSmooth = FloatArray(0)
            lastSubject = null
            segBusy = false
        }

        val useCine = cinematic && previewMatrix != null && fboR != null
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
            bind2d(1, fboP2?.tex ?: 0)
            GLES20.glUniform1i(locMainBlur, 1)
            bind2d(2, fboR?.tex ?: 0)
            GLES20.glUniform1i(locMainMaskR, 2)
            GLES20.glUniform1f(locMainStrength, cineStrength)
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
            val refine = Prog(VERTEX_SHADER, REFINE_FRAGMENT)
            val premult = Prog(VERTEX_SHADER, PREMULT_FRAGMENT)
            val blur = Prog(VERTEX_SHADER, BLUR_FRAGMENT)
            val spiral = Prog(VERTEX_SHADER, SPIRAL_FRAGMENT)
            if (spiral.id == 0 || main.id == 0 || copy.id == 0 || refine.id == 0 || premult.id == 0 || blur.id == 0) {
                return false
            }
            progMain = main
            progCopy = copy
            progRefine = refine
            progPremult = premult
            progBlur = blur
            progSpiral = spiral
            locSpiralTex = spiral.u("sTex2D")
            locSpiralRadius = spiral.u("uRadius")
            locMainTex = main.u("sTex")
            locMainBlur = main.u("uBlur")
            locMainMaskR = main.u("uMaskR")
            locMainStrength = main.u("uStrength")
            locMainMode = main.u("uMode")
            locMainCine = main.u("uCine")
            locCopyTex = copy.u("sTex")
            locRefineImg = refine.u("uImg")
            locRefineMask = refine.u("uMask")
            locRefineInv = refine.u("uMaskInv")
            locRefineTexel = refine.u("uTexel")
            locPremultImg = premult.u("uImg")
            locPremultMask = premult.u("uMaskR")
            locPremultStrength = premult.u("uStrength")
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

            // Masker awal: semua dianggap subjek (tidak ada blur sampai masker pertama datang)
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
            subjectSegmenter?.close()
            subjectSegmenter = null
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
