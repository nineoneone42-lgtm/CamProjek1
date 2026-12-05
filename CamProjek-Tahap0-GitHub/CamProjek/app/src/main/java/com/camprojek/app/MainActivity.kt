package com.camprojek.app

import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.graphics.ImageFormat
import android.graphics.Typeface
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.media.MediaRecorder
import android.os.Build
import android.os.Bundle
import android.util.Size
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import kotlin.math.sqrt

/**
 * Tahap 0: pengecek kemampuan kamera.
 * Hanya membaca karakteristik kamera lewat Camera2, tidak membuka kamera
 * dan tidak membutuhkan izin apa pun.
 */
class MainActivity : Activity() {

    private var report: String = ""

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        report = try {
            buildReport()
        } catch (e: Exception) {
            "Gagal membuat laporan: ${e.javaClass.simpleName}: ${e.message}"
        }

        val pad = (16 * resources.displayMetrics.density).toInt()

        val button = Button(this).apply {
            text = "Salin laporan"
            setOnClickListener { copyReport() }
        }
        val textView = TextView(this).apply {
            text = report
            typeface = Typeface.MONOSPACE
            textSize = 12f
            setTextIsSelectable(true)
        }
        val scroll = ScrollView(this).apply { addView(textView) }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(pad, pad * 2, pad, pad)
            addView(
                button,
                LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                )
            )
            addView(
                scroll,
                LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    0,
                    1f
                )
            )
        }
        setContentView(root)
    }

    private fun copyReport() {
        val clipboard = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        clipboard.setPrimaryClip(ClipData.newPlainText("laporan kamera", report))
        Toast.makeText(this, "Laporan disalin", Toast.LENGTH_SHORT).show()
    }

    private fun buildReport(): String {
        val sb = StringBuilder()
        sb.appendLine("LAPORAN KEMAMPUAN KAMERA (Camera2)")
        sb.appendLine("Perangkat: ${Build.MANUFACTURER} ${Build.MODEL}")
        sb.appendLine("Android: ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})")

        val manager = getSystemService(Context.CAMERA_SERVICE) as CameraManager
        val ids = manager.cameraIdList
        sb.appendLine("ID kamera yang terlihat: ${ids.joinToString()}")

        if (Build.VERSION.SDK_INT >= 30) {
            val concurrent = manager.concurrentCameraIds
            sb.appendLine(
                "Kombinasi kamera bersamaan: " +
                    if (concurrent.isEmpty()) "tidak ada" else concurrent.toString()
            )
        }

        for (id in ids) {
            sb.appendLine()
            sb.appendLine("---- Kamera $id ----")
            describeCamera(sb, manager.getCameraCharacteristics(id))
        }
        return sb.toString()
    }

    private fun describeCamera(sb: StringBuilder, c: CameraCharacteristics) {
        val facing = when (c.get(CameraCharacteristics.LENS_FACING)) {
            CameraCharacteristics.LENS_FACING_FRONT -> "Depan"
            CameraCharacteristics.LENS_FACING_BACK -> "Belakang"
            CameraCharacteristics.LENS_FACING_EXTERNAL -> "Eksternal"
            else -> "Tidak diketahui"
        }
        sb.appendLine("Arah: $facing")

        val level = when (c.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)) {
            CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY -> "LEGACY"
            CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LIMITED -> "LIMITED"
            CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_FULL -> "FULL"
            CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_3 -> "LEVEL_3"
            CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_EXTERNAL -> "EXTERNAL"
            else -> "?"
        }
        sb.appendLine("Level hardware Camera2: $level")

        val caps = c.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES) ?: IntArray(0)
        sb.appendLine("Kapabilitas: " + caps.joinToString { CAPS[it] ?: "ID_$it" })
        sb.appendLine(
            "  RAW: ${yn(3 in caps)} | Manual sensor: ${yn(1 in caps)} | " +
                "High-speed: ${yn(9 in caps)} | Multi-kamera logis: ${yn(11 in caps)}"
        )

        if (Build.VERSION.SDK_INT >= 28) {
            val physical = c.physicalCameraIds
            if (physical.isNotEmpty()) {
                sb.appendLine("Kamera fisik di dalamnya: ${physical.joinToString()}")
            }
        }

        val sensorSize = c.get(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
        val focals = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
        if (focals != null) {
            val text = focals.joinToString { f ->
                if (sensorSize != null) {
                    val diag = sqrt(
                        sensorSize.width * sensorSize.width +
                            sensorSize.height * sensorSize.height
                    )
                    val equivalent = f * 43.27f / diag
                    "%.2f mm (setara ~%.0f mm di 35mm)".format(f, equivalent)
                } else {
                    "%.2f mm".format(f)
                }
            }
            sb.appendLine("Focal length: $text")
        }

        val pixels = c.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
        if (pixels != null) {
            val mp = pixels.width.toLong() * pixels.height / 1_000_000.0
            sb.appendLine("Sensor: ${pixels.width}x${pixels.height} (%.1f MP)".format(mp))
        }

        val apertures = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_APERTURES)
        if (apertures != null) {
            sb.appendLine("Aperture: " + apertures.joinToString { a -> "f/$a" })
        }

        val iso = c.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
        if (iso != null) {
            sb.appendLine("ISO: ${iso.lower} - ${iso.upper}")
        }
        val shutter = c.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE)
        if (shutter != null) {
            sb.appendLine("Shutter: ${shutter.lower / 1000} us - ${shutter.upper / 1_000_000} ms")
        }

        val ois = c.get(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
        sb.appendLine("OIS (stabilisasi optik): " + yn(ois != null && 1 in ois))
        val eis = c.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES)
        sb.appendLine("EIS (stabilisasi video): " + yn(eis != null && 1 in eis))
        if (Build.VERSION.SDK_INT >= 33) {
            sb.appendLine("Stabilisasi preview: " + yn(eis != null && 2 in eis))
        }

        val maxZoom = c.get(CameraCharacteristics.SCALER_AVAILABLE_MAX_DIGITAL_ZOOM)
        if (maxZoom != null) {
            sb.appendLine("Zoom digital maks: ${maxZoom}x")
        }
        if (Build.VERSION.SDK_INT >= 30) {
            val zoomRange = c.get(CameraCharacteristics.CONTROL_ZOOM_RATIO_RANGE)
            if (zoomRange != null) {
                sb.appendLine("Rentang zoom ratio: ${zoomRange.lower}x - ${zoomRange.upper}x")
            }
        }

        val flash = c.get(CameraCharacteristics.FLASH_INFO_AVAILABLE)
        sb.appendLine("Flash: " + yn(flash == true))

        val map = c.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
        if (map != null) {
            val formats = map.outputFormats
            val heic = if (Build.VERSION.SDK_INT >= 28) {
                " HEIC=${yn(ImageFormat.HEIC in formats)}"
            } else {
                ""
            }
            sb.appendLine(
                "Format keluaran: JPEG=${yn(ImageFormat.JPEG in formats)} " +
                    "YUV=${yn(ImageFormat.YUV_420_888 in formats)} " +
                    "RAW=${yn(ImageFormat.RAW_SENSOR in formats)}" + heic
            )
            sb.appendLine("Resolusi JPEG maks: ${maxSize(map.getOutputSizes(ImageFormat.JPEG))}")
            if (ImageFormat.RAW_SENSOR in formats) {
                sb.appendLine(
                    "Resolusi RAW maks: ${maxSize(map.getOutputSizes(ImageFormat.RAW_SENSOR))}"
                )
            }
            sb.appendLine(
                "Resolusi video maks: ${maxSize(map.getOutputSizes(MediaRecorder::class.java))}"
            )

            val highSpeed = map.highSpeedVideoSizes
            if (highSpeed != null && highSpeed.isNotEmpty()) {
                sb.appendLine("High-speed video (slo-mo):")
                for (size in highSpeed) {
                    val ranges = map.getHighSpeedVideoFpsRangesFor(size)
                    val text = ranges.joinToString { "${it.lower}-${it.upper}" }
                    sb.appendLine("  ${size.width}x${size.height}: $text fps")
                }
            } else {
                sb.appendLine("High-speed video (slo-mo): tidak tersedia")
            }
        }
    }

    private fun maxSize(sizes: Array<Size>?): String {
        val best = sizes?.maxByOrNull { it.width.toLong() * it.height } ?: return "-"
        return "${best.width}x${best.height}"
    }

    private fun yn(value: Boolean) = if (value) "ya" else "tidak"

    companion object {
        private val CAPS = mapOf(
            0 to "BACKWARD_COMPATIBLE",
            1 to "MANUAL_SENSOR",
            2 to "MANUAL_POST_PROCESSING",
            3 to "RAW",
            4 to "PRIVATE_REPROCESSING",
            5 to "READ_SENSOR_SETTINGS",
            6 to "BURST_CAPTURE",
            7 to "YUV_REPROCESSING",
            8 to "DEPTH_OUTPUT",
            9 to "CONSTRAINED_HIGH_SPEED_VIDEO",
            10 to "MOTION_TRACKING",
            11 to "LOGICAL_MULTI_CAMERA",
            12 to "MONOCHROME",
            13 to "SECURE_IMAGE_DATA",
            14 to "SYSTEM_CAMERA",
            15 to "OFFLINE_PROCESSING",
            16 to "ULTRA_HIGH_RESOLUTION_SENSOR",
            17 to "REMOSAIC_REPROCESSING",
            18 to "DYNAMIC_RANGE_TEN_BIT",
            19 to "STREAM_USE_CASE",
            20 to "COLOR_SPACE_PROFILES"
        )
    }
}
