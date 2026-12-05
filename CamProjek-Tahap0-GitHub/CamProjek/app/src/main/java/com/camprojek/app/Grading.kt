package com.camprojek.app

import android.graphics.Bitmap
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/**
 * Grading warna "natural ala iPhone standar" (versi 2):
 * 1. Netralisasi warna cahaya sebagian (white balance), supaya cahaya lampu kuning tidak terlalu dominan.
 * 2. Kurva nada: bayangan terangkat dan kontras tengah lebih tegas.
 * 3. Kontras lokal (clarity) supaya detail terlihat "tajam".
 * 4. Vibrance: warna pucat dinaikkan lebih banyak, warna kulit dijaga.
 */
object Grading {

    // --- Parameter gaya (ubah di sini untuk menyetel) ---
    private const val WB_STRENGTH = 0.6f     // kekuatan netralisasi warna cahaya (0 = mati)
    private const val WB_MIN = 0.85f
    private const val WB_MAX = 1.15f
    private const val WARM_R = 1.006f        // sisa kehangatan tipis
    private const val WARM_B = 0.994f
    private const val CLARITY = 0.35f        // kekuatan kontras lokal
    private const val VIBRANCE_BASE = 261    // 261/256 = sekitar 1,02x
    private const val VIBRANCE_BOOST = 72    // tambahan untuk warna pucat
    private const val BLOCK = 8              // faktor pengecilan untuk kontras lokal

    private val weightLut = FloatArray(256) { i ->
        val l = i / 255f
        4f * l * (1f - l)
    }

    /** Kurva nada: masukan 0..1, keluaran 0..1. */
    fun tone(x: Float): Float {
        val inv = 1f - x
        var y = x + 0.60f * x * inv * inv * inv // angkat bayangan
        val s = y * y * (3f - 2f * y)
        y += 0.28f * (s - y) // kontras tengah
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

    /** Blur kotak terpisah (horizontal lalu vertikal) dengan tepi diperpanjang. */
    private fun boxBlur(src: FloatArray, w: Int, h: Int, radius: Int): FloatArray {
        val tmp = FloatArray(src.size)
        val dst = FloatArray(src.size)
        val size = (2 * radius + 1).toFloat()

        for (y in 0 until h) {
            val row = y * w
            var acc = 0f
            for (k in -radius..radius) acc += src[row + k.coerceIn(0, w - 1)]
            for (x in 0 until w) {
                tmp[row + x] = acc / size
                val add = (x + radius + 1).coerceAtMost(w - 1)
                val sub = (x - radius).coerceAtLeast(0)
                acc += src[row + add] - src[row + sub]
            }
        }
        for (x in 0 until w) {
            var acc = 0f
            for (k in -radius..radius) acc += tmp[k.coerceIn(0, h - 1) * w + x]
            for (y in 0 until h) {
                dst[y * w + x] = acc / size
                val add = (y + radius + 1).coerceAtMost(h - 1)
                val sub = (y - radius).coerceAtLeast(0)
                acc += tmp[add * w + x] - tmp[sub * w + x]
            }
        }
        return dst
    }

    /** Menerapkan grading langsung pada bitmap (harus mutable). */
    fun process(bitmap: Bitmap) {
        val w = bitmap.width
        val h = bitmap.height

        // 1) Estimasi warna cahaya dari piksel yang tidak terlalu berwarna
        var sumR = 0L
        var sumG = 0L
        var sumB = 0L
        var count = 0L
        var sy = 0
        while (sy < h) {
            var sx = 0
            while (sx < w) {
                val p = bitmap.getPixel(sx, sy)
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                val mx = max(r, max(g, b))
                val mn = min(r, min(g, b))
                if (mx in 21..246 && (mx - mn) * 10 < mx * 6) {
                    sumR += r
                    sumG += g
                    sumB += b
                    count++
                }
                sx += 16
            }
            sy += 16
        }

        var gainR = 1f
        var gainB = 1f
        if (count > 50) {
            val avgR = sumR.toFloat() / count
            val avgG = sumG.toFloat() / count
            val avgB = sumB.toFloat() / count
            if (avgR > 1f && avgB > 1f) {
                gainR = (1f + WB_STRENGTH * (avgG / avgR - 1f)).coerceIn(WB_MIN, WB_MAX)
                gainB = (1f + WB_STRENGTH * (avgG / avgB - 1f)).coerceIn(WB_MIN, WB_MAX)
            }
        }
        gainR *= WARM_R
        gainB *= WARM_B

        // 2) Tabel nada per kanal (sudah termasuk koreksi warna cahaya)
        val lutR = IntArray(256)
        val lutG = IntArray(256)
        val lutB = IntArray(256)
        for (i in 0..255) {
            val x = i / 255f
            lutR[i] = clampFloat(tone(min(1f, x * gainR)) * 255f)
            lutG[i] = clampFloat(tone(x) * 255f)
            lutB[i] = clampFloat(tone(min(1f, x * gainB)) * 255f)
        }

        // 3) Peta kecerahan versi kecil yang di-blur (untuk kontras lokal)
        val sw = max(1, w / BLOCK)
        val sh = max(1, h / BLOCK)
        val small = Bitmap.createScaledBitmap(bitmap, sw, sh, true)
        val sp = IntArray(sw * sh)
        small.getPixels(sp, 0, sw, 0, 0, sw, sh)
        if (small !== bitmap) small.recycle()
        var blur = FloatArray(sw * sh)
        for (i in sp.indices) {
            val p = sp[i]
            val r = lutR[(p shr 16) and 0xFF]
            val g = lutG[(p shr 8) and 0xFF]
            val b = lutB[p and 0xFF]
            blur[i] = ((77 * r + 150 * g + 29 * b) shr 8).toFloat()
        }
        blur = boxBlur(blur, sw, sh, 3)
        blur = boxBlur(blur, sw, sh, 3)

        val x0 = IntArray(w)
        val x1 = IntArray(w)
        val fx = FloatArray(w)
        for (x in 0 until w) {
            val u = (x + 0.5f) / BLOCK - 0.5f
            val i0 = floor(u).toInt()
            fx[x] = u - i0
            x0[x] = i0.coerceIn(0, sw - 1)
            x1[x] = (i0 + 1).coerceIn(0, sw - 1)
        }

        // 4) Proses per pita baris
        val rowsPerBand = 64
        val buf = IntArray(w * rowsPerBand)
        var y = 0
        while (y < h) {
            val n = min(rowsPerBand, h - y)
            bitmap.getPixels(buf, 0, w, 0, y, w, n)
            for (row in 0 until n) {
                val v = (y + row + 0.5f) / BLOCK - 0.5f
                val j0 = floor(v).toInt()
                val fy = v - j0
                val rowA = j0.coerceIn(0, sh - 1) * sw
                val rowB = (j0 + 1).coerceIn(0, sh - 1) * sw
                val offset = row * w
                for (x in 0 until w) {
                    val p = buf[offset + x]
                    var r = lutR[(p shr 16) and 0xFF]
                    var g = lutG[(p shr 8) and 0xFF]
                    var b = lutB[p and 0xFF]

                    // kontras lokal
                    val lp = (77 * r + 150 * g + 29 * b) shr 8
                    val fxx = fx[x]
                    val top = blur[rowA + x0[x]] * (1f - fxx) + blur[rowA + x1[x]] * fxx
                    val bottom = blur[rowB + x0[x]] * (1f - fxx) + blur[rowB + x1[x]] * fxx
                    val local = top * (1f - fy) + bottom * fy
                    val delta = Math.round(CLARITY * (lp - local) * weightLut[lp])
                    r = clampInt(r + delta)
                    g = clampInt(g + delta)
                    b = clampInt(b + delta)

                    // vibrance (warna kulit dijaga)
                    val mx = max(r, max(g, b))
                    val mn = min(r, min(g, b))
                    val sat = if (mx == 0) 0 else ((mx - mn) shl 8) / mx
                    var boost = VIBRANCE_BASE + ((VIBRANCE_BOOST * (256 - sat)) shr 8)
                    if (r >= g && g >= b) {
                        val dd = r - b
                        if (dd > 0) {
                            val ratio = ((g - b) shl 8) / dd
                            if (ratio in 41..179) boost = 256 + ((boost - 256) shr 1)
                        }
                    }
                    val l = (77 * r + 150 * g + 29 * b) shr 8
                    r = clampInt(l + (((r - l) * boost) shr 8))
                    g = clampInt(l + (((g - l) * boost) shr 8))
                    b = clampInt(l + (((b - l) * boost) shr 8))

                    buf[offset + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                }
            }
            bitmap.setPixels(buf, 0, w, 0, y, w, n)
            y += n
        }
    }
}
