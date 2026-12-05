package com.camprojek.app

import android.graphics.Bitmap

/**
 * Grading warna "natural ala iPhone standar":
 * bayangan sedikit terangkat, kontras tengah lembut, saturasi sedikit naik,
 * dan white balance sedikit hangat. Dihitung dengan tabel (LUT) supaya cepat.
 */
object Grading {

    private const val SATURATION = 270 // 270/256 = sekitar 1,055x

    private val lutR = IntArray(256)
    private val lutG = IntArray(256)
    private val lutB = IntArray(256)

    init {
        for (i in 0..255) {
            val t = tone(i / 255f) * 255f
            lutR[i] = clampFloat(t * 1.012f)
            lutG[i] = clampFloat(t)
            lutB[i] = clampFloat(t * 0.988f)
        }
    }

    /** Kurva nada: masukan 0..1, keluaran 0..1. */
    fun tone(x: Float): Float {
        val inv = 1f - x
        var y = x + 0.45f * x * inv * inv * inv // angkat bayangan
        val s = y * y * (3f - 2f * y)
        y += 0.18f * (s - y) // kontras tengah lembut
        return y
    }

    private fun clampFloat(v: Float): Int {
        if (v <= 0f) return 0
        if (v >= 255f) return 255
        return (v + 0.5f).toInt()
    }

    private fun clampInt(v: Int): Int {
        if (v < 0) return 0
        if (v > 255) return 255
        return v
    }

    /** Menerapkan grading langsung pada bitmap (harus mutable). */
    fun process(bitmap: Bitmap) {
        val w = bitmap.width
        val h = bitmap.height
        val rowsPerBand = 128
        val buf = IntArray(w * rowsPerBand)
        var y = 0
        while (y < h) {
            val n = minOf(rowsPerBand, h - y)
            bitmap.getPixels(buf, 0, w, 0, y, w, n)
            val count = w * n
            for (i in 0 until count) {
                val p = buf[i]
                var r = lutR[(p shr 16) and 0xFF]
                var g = lutG[(p shr 8) and 0xFF]
                var b = lutB[p and 0xFF]
                val l = (77 * r + 150 * g + 29 * b) shr 8
                r = clampInt(l + (((r - l) * SATURATION) shr 8))
                g = clampInt(l + (((g - l) * SATURATION) shr 8))
                b = clampInt(l + (((b - l) * SATURATION) shr 8))
                buf[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
            bitmap.setPixels(buf, 0, w, 0, y, w, n)
            y += n
        }
    }
}
