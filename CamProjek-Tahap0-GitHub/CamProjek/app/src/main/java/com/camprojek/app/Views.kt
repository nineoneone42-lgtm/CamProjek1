package com.camprojek.app

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.view.View
import kotlin.math.abs

/** Garis bantu rule of thirds. */
class GridOverlayView(context: Context) : View(context) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(150, 255, 255, 255)
        strokeWidth = 1.5f * resources.displayMetrics.density
    }

    override fun onDraw(canvas: Canvas) {
        val w = width.toFloat()
        val h = height.toFloat()
        for (i in 1..2) {
            canvas.drawLine(w * i / 3f, 0f, w * i / 3f, h, paint)
            canvas.drawLine(0f, h * i / 3f, w, h * i / 3f, paint)
        }
    }
}

/** Indikator level: garis horizon yang menjadi kuning saat HP lurus. */
class LevelView(context: Context) : View(context) {
    private val density = resources.displayMetrics.density
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        strokeWidth = 2f * density
        strokeCap = Paint.Cap.ROUND
    }
    private var tilt = 0f
    private var shown = false

    /** tiltDegrees: kemiringan HP searah jarum jam, dalam derajat. */
    fun update(tiltDegrees: Float, show: Boolean) {
        tilt = tiltDegrees
        shown = show
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        if (!shown) return
        val cx = width / 2f
        val cy = height / 2f
        val half = 36f * density
        val gap = 70f * density
        val tick = 20f * density
        val base = Math.round(tilt / 90f) * 90f
        val aligned = abs(tilt - base) <= 1f

        paint.color = Color.argb(200, 255, 255, 255)
        canvas.save()
        canvas.rotate(-base, cx, cy)
        canvas.drawLine(cx - gap - tick, cy, cx - gap, cy, paint)
        canvas.drawLine(cx + gap, cy, cx + gap + tick, cy, paint)
        canvas.restore()

        paint.color = if (aligned) 0xFFFFD60A.toInt() else Color.argb(220, 255, 255, 255)
        canvas.save()
        canvas.rotate(-tilt, cx, cy)
        canvas.drawLine(cx - half, cy, cx + half, cy, paint)
        canvas.restore()
    }
}

/** Kotak kuning penanda titik fokus. */
class FocusRingView(context: Context) : View(context) {
    private val density = resources.displayMetrics.density
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        strokeWidth = 2f * density
        color = 0xFFFFD60A.toInt()
    }
    private var cx = 0f
    private var cy = 0f
    private var active = false
    private val hideRunnable = Runnable {
        active = false
        invalidate()
    }

    fun show(x: Float, y: Float, locked: Boolean) {
        cx = x
        cy = y
        active = true
        invalidate()
        removeCallbacks(hideRunnable)
        if (!locked) postDelayed(hideRunnable, 1500)
    }

    fun clear() {
        removeCallbacks(hideRunnable)
        active = false
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        if (!active) return
        val s = 38f * density
        canvas.drawRect(cx - s, cy - s, cx + s, cy + s, paint)
    }
}

/** Tombol rana: putih (foto), merah (video siap), kotak merah (sedang merekam). */
class ShutterView(context: Context) : View(context) {

    companion object {
        const val PHOTO = 0
        const val VIDEO = 1
        const val RECORDING = 2
    }

    var state: Int = PHOTO
        set(value) {
            field = value
            invalidate()
        }

    private val ring = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        style = Paint.Style.STROKE
        color = Color.WHITE
    }
    private val fill = Paint(Paint.ANTI_ALIAS_FLAG)

    init {
        isClickable = true
    }

    override fun drawableStateChanged() {
        super.drawableStateChanged()
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        val cx = width / 2f
        val cy = height / 2f
        val r = minOf(width, height) / 2f
        ring.strokeWidth = r * 0.08f
        canvas.drawCircle(cx, cy, r - ring.strokeWidth / 2f, ring)
        when (state) {
            RECORDING -> {
                fill.color = 0xFFE5322D.toInt()
                val s = r * 0.36f
                canvas.drawRoundRect(cx - s, cy - s, cx + s, cy + s, s * 0.3f, s * 0.3f, fill)
            }
            VIDEO -> {
                fill.color = if (isPressed) 0xFFB02420.toInt() else 0xFFE5322D.toInt()
                canvas.drawCircle(cx, cy, r * 0.78f, fill)
            }
            else -> {
                fill.color = if (isPressed) 0xFFBBBBBB.toInt() else Color.WHITE
                canvas.drawCircle(cx, cy, r * 0.78f, fill)
            }
        }
    }
}
