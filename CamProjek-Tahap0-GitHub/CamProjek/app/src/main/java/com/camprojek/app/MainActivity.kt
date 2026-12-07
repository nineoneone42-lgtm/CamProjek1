package com.camprojek.app

import android.Manifest
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Matrix
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.CaptureResult
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.TonemapCurve
import android.net.Uri
import android.os.Bundle
import android.os.CountDownTimer
import android.os.Environment
import android.provider.MediaStore
import android.util.Size
import android.view.GestureDetector
import android.view.Gravity
import android.view.MotionEvent
import android.view.OrientationEventListener
import android.view.ScaleGestureDetector
import android.view.Surface
import android.view.View
import android.view.ViewGroup
import android.view.WindowManager
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.core.AspectRatio
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.CameraState
import androidx.camera.core.FocusMeteringAction
import androidx.camera.core.ImageCapture
import androidx.camera.core.ImageCaptureException
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.UseCase
import androidx.camera.core.UseCaseGroup
import androidx.camera.core.ZoomState
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.video.FallbackStrategy
import androidx.camera.video.FileOutputOptions
import androidx.camera.video.MediaStoreOutputOptions
import androidx.camera.video.Quality
import androidx.camera.video.QualitySelector
import androidx.camera.video.Recorder
import androidx.camera.video.Recording
import androidx.camera.video.VideoCapture
import androidx.camera.video.VideoRecordEvent
import androidx.camera.view.PreviewView
import androidx.lifecycle.LiveData
import androidx.lifecycle.Observer
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.max
import kotlin.math.min

private const val MATCH = ViewGroup.LayoutParams.MATCH_PARENT
private const val WRAP = ViewGroup.LayoutParams.WRAP_CONTENT
private val YELLOW = 0xFFFFD60A.toInt()
private val RED = 0xFFE5322D.toInt()

/**
 * Cam Projek - Tahap 2.
 * Foto (grading "natural ala iPhone") dan video (jeda, kualitas, stabilisasi, senter),
 * grid, level, timer, fokus ketuk / tahan, zoom, dan ganti kamera depan-belakang.
 */
class MainActivity : ComponentActivity(), SensorEventListener {

    // ---- tampilan ----
    private lateinit var previewFrame: FrameLayout
    private lateinit var bottomBar: FrameLayout
    private lateinit var previewView: PreviewView
    private lateinit var gridOverlay: GridOverlayView
    private lateinit var levelView: LevelView
    private lateinit var focusRing: FocusRingView
    private lateinit var flashButton: TextView
    private lateinit var timerButton: TextView
    private lateinit var gridButton: TextView
    private lateinit var gradeButton: TextView
    private lateinit var qualityButton: TextView
    private lateinit var stabButton: TextView
    private lateinit var fpsButton: TextView
    private lateinit var topBar2: LinearLayout
    private lateinit var glButton: TextView
    private lateinit var modeCinema: TextView
    private lateinit var cineControls: LinearLayout
    private lateinit var blurLabel: TextView
    private lateinit var engineButton: TextView
    private var engineMode = 0
    private var lutOn = false
    private var lutLoaded = false
    private var blurPercent = 60
    private lateinit var modePhoto: TextView
    private lateinit var modeVideo: TextView
    private lateinit var sideButton: TextView
    private lateinit var zoomLabel: TextView
    private lateinit var countdownText: TextView
    private lateinit var lockLabel: TextView
    private lateinit var statusLabel: TextView
    private lateinit var recTimer: TextView
    private lateinit var thumbnail: ImageView
    private lateinit var shutter: ShutterView
    private var photoPreviewHeight = 0

    // ---- kamera ----
    private var provider: ProcessCameraProvider? = null
    private var camera: Camera? = null
    private var imageCapture: ImageCapture? = null
    private var videoCapture: VideoCapture<Recorder>? = null
    private var recording: Recording? = null
    private var lensFacing = CameraSelector.LENS_FACING_BACK
    private var zoomLive: LiveData<ZoomState>? = null
    private val zoomObserver = Observer<ZoomState> { state ->
        zoomLabel.text = String.format(Locale.US, "%.1fx", state.zoomRatio)
    }

    // ---- pengaturan ----
    private val flashModes = intArrayOf(
        ImageCapture.FLASH_MODE_OFF,
        ImageCapture.FLASH_MODE_AUTO,
        ImageCapture.FLASH_MODE_ON
    )
    private val flashNames = arrayOf("Mati", "Auto", "Nyala")
    private val timerValues = intArrayOf(0, 3, 10)
    private val timerNames = arrayOf("Mati", "3 dtk", "10 dtk")
    private var flashIndex = 0
    private var timerIndex = 0
    private var gridOn = false
    private var gradeOn = true
    private var logOn = false
    private var glOn = false
    private var cinematicOn = false
    private val glProcessor: GlVideoProcessor by lazy { GlVideoProcessor(applicationContext) }
    private var oisSupported = false
    private var videoMode = false
    private var torchOn = false
    private var stabilizationOn = true
    private var recordingHasAudio = false
    private var currentVideoFile: File? = null
    private var audioRetried = false
    private var paused = false
    private var qualityChosen: Quality = Quality.FHD
    private var qualityOptions: List<Quality> = listOf(Quality.FHD)
    private var fpsChosen = 30
    private var fpsOptions: List<Int> = listOf(30)
    private var eisSupported: Boolean? = null
    @Volatile private var eisState = -1
    private var toneSupported: Boolean? = null
    private var toneMaxPoints = 0
    @Volatile private var toneState = -1
    private var fpsInfo = "-"
    @Volatile private var fpsActual = 0
    private var camStateLive: LiveData<CameraState>? = null
    private val camStateObserver = Observer<CameraState> { state ->
        if (state.error != null && videoMode && glOn) {
            glOn = false
            cinematicOn = false
            applyModeUi()
            Toast.makeText(this, "Mode GL gagal dijalankan, kembali ke mode biasa", Toast.LENGTH_LONG).show()
            updateLabels()
            bindUseCases()
        } else if (state.error != null && videoMode && fpsChosen == 60) {
            fpsChosen = 30
            Toast.makeText(this, "60 fps ditolak kamera, kembali ke 30 fps", Toast.LENGTH_LONG).show()
            updateLabels()
            bindUseCases()
        }
    }

    // ---- status ----
    private var countDown: CountDownTimer? = null
    private var pending = 0
    private var lastUri: Uri? = null
    private var lastIsVideo = false
    private val cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val processExecutor: ExecutorService = Executors.newSingleThreadExecutor()

    // ---- sensor ----
    private lateinit var sensorManager: SensorManager
    private var gx = 0f
    private var gy = 9.8f
    private var gz = 0f

    private val orientationListener: OrientationEventListener by lazy {
        object : OrientationEventListener(this) {
            override fun onOrientationChanged(orientation: Int) {
                if (orientation == OrientationEventListener.ORIENTATION_UNKNOWN) return
                val rotation = when {
                    orientation in 45..134 -> Surface.ROTATION_270
                    orientation in 135..224 -> Surface.ROTATION_180
                    orientation in 225..314 -> Surface.ROTATION_90
                    else -> Surface.ROTATION_0
                }
                imageCapture?.targetRotation = rotation
                if (recording == null) videoCapture?.targetRotation = rotation
            }
        }
    }

    private val permissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) {
                startCamera()
            } else {
                Toast.makeText(
                    this,
                    "Izin kamera ditolak. Aktifkan lewat Pengaturan > Aplikasi > Cam Projek.",
                    Toast.LENGTH_LONG
                ).show()
            }
        }

    private val modelPicker =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) {
                processExecutor.execute {
                    val ok = try {
                        contentResolver.openInputStream(uri)?.use { input ->
                            java.io.File(filesDir, "midas.tflite").outputStream().use { out ->
                                input.copyTo(out)
                            }
                        }
                        true
                    } catch (e: Exception) {
                        false
                    }
                    runOnUiThread {
                        if (ok) {
                            glProcessor.engine = engineMode
                            Toast.makeText(this, "Model MiDaS tersimpan, siap dipakai", Toast.LENGTH_SHORT).show()
                        } else {
                            Toast.makeText(this, "Gagal menyalin model MiDaS", Toast.LENGTH_LONG).show()
                        }
                    }
                }
            }
        }

    private val lutPicker =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) importLut(uri)
        }

    private val audioPermissionLauncher =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (!granted) {
                Toast.makeText(this, "Tanpa izin mikrofon, video direkam tanpa suara.", Toast.LENGTH_LONG).show()
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        window.statusBarColor = Color.BLACK
        window.navigationBarColor = Color.BLACK
        sensorManager = getSystemService(Context.SENSOR_SERVICE) as SensorManager

        setContentView(buildUi())
        setupPreviewTouch()
        applyModeUi()
        updateLabels()

        if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            startCamera()
        } else {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    override fun onResume() {
        super.onResume()
        val accelerometer = sensorManager.getDefaultSensor(Sensor.TYPE_ACCELEROMETER)
        if (accelerometer != null) {
            sensorManager.registerListener(this, accelerometer, SensorManager.SENSOR_DELAY_UI)
        }
        if (orientationListener.canDetectOrientation()) orientationListener.enable()
    }

    override fun onPause() {
        super.onPause()
        sensorManager.unregisterListener(this)
        orientationListener.disable()
    }

    override fun onDestroy() {
        super.onDestroy()
        countDown?.cancel()
        recording?.stop()
        cameraExecutor.shutdown()
        processExecutor.shutdown()
        if (glOn) glProcessor.release()
    }

    // ------------------------------------------------------------------
    // Antarmuka
    // ------------------------------------------------------------------

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density + 0.5f).toInt()

    private fun topButton(onClick: () -> Unit): TextView = TextView(this).apply {
        setTextColor(Color.WHITE)
        textSize = 12f
        gravity = Gravity.CENTER
        setOnClickListener { onClick() }
    }

    private fun buildUi(): View {
        val screenW = resources.displayMetrics.widthPixels
        photoPreviewHeight = screenW * 4 / 3

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setBackgroundColor(Color.BLACK)
        }

        // Bar atas
        val topBar = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        flashButton = topButton { cycleFlash() }
        timerButton = topButton { cycleTimer() }
        gridButton = topButton { toggleGrid() }
        gradeButton = topButton { toggleGrade() }
        qualityButton = topButton { cycleQuality() }
        stabButton = topButton { toggleStabilization() }
        stabButton.setOnLongClickListener {
            dumpCameraKeys()
            true
        }
        fpsButton = topButton { cycleFps() }
        glButton = topButton { toggleGl() }
        val topButtons = listOf(flashButton, timerButton, gridButton, gradeButton)
        for (button in topButtons) {
            topBar.addView(button, LinearLayout.LayoutParams(0, MATCH, 1f))
        }
        root.addView(topBar, LinearLayout.LayoutParams(MATCH, dp(52)))

        // Baris kedua khusus mode video
        topBar2 = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            visibility = View.GONE
        }
        for (button in listOf(qualityButton, fpsButton, stabButton, glButton)) {
            topBar2.addView(button, LinearLayout.LayoutParams(0, MATCH, 1f))
        }
        root.addView(topBar2, LinearLayout.LayoutParams(MATCH, dp(40)))

        // Area preview
        previewFrame = FrameLayout(this)
        previewView = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
        previewFrame.addView(previewView, FrameLayout.LayoutParams(MATCH, MATCH))

        gridOverlay = GridOverlayView(this).apply { visibility = View.GONE }
        previewFrame.addView(gridOverlay, FrameLayout.LayoutParams(MATCH, MATCH))

        levelView = LevelView(this)
        previewFrame.addView(levelView, FrameLayout.LayoutParams(MATCH, MATCH))

        focusRing = FocusRingView(this)
        previewFrame.addView(focusRing, FrameLayout.LayoutParams(MATCH, MATCH))

        zoomLabel = TextView(this).apply {
            text = "1.0x"
            setTextColor(YELLOW)
            textSize = 13f
            gravity = Gravity.CENTER
            setBackgroundColor(Color.argb(120, 0, 0, 0))
            setPadding(dp(14), dp(6), dp(14), dp(6))
            setOnClickListener { toggleQuickZoom() }
        }
        previewFrame.addView(
            zoomLabel,
            FrameLayout.LayoutParams(WRAP, WRAP, Gravity.BOTTOM or Gravity.CENTER_HORIZONTAL)
                .apply { bottomMargin = dp(12) }
        )

        // Kontrol mode sinema: mesin pengenal dan tingkat blur
        engineButton = TextView(this).apply {
            text = "Mesin: Cepat"
            minWidth = dp(112)
            setTextColor(YELLOW)
            textSize = 12f
            setPadding(dp(10), dp(8), dp(10), dp(8))
            setOnClickListener { toggleEngine() }
        }
        blurLabel = TextView(this).apply {
            text = "Blur 60%"
            setTextColor(Color.WHITE)
            textSize = 12f
            setPadding(dp(8), 0, dp(8), 0)
        }
        val blurSeek = SeekBar(this).apply {
            max = 100
            progress = blurPercent
            setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
                override fun onProgressChanged(seekBar: SeekBar?, value: Int, fromUser: Boolean) {
                    blurPercent = value
                    blurLabel.text = "Blur $value%"
                    glProcessor.blurStrength = value / 100f
                }

                override fun onStartTrackingTouch(seekBar: SeekBar?) {}
                override fun onStopTrackingTouch(seekBar: SeekBar?) {}
            })
        }
        cineControls = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            setBackgroundColor(Color.argb(120, 0, 0, 0))
            visibility = View.GONE
            addView(engineButton, LinearLayout.LayoutParams(WRAP, WRAP))
            addView(blurLabel, LinearLayout.LayoutParams(WRAP, WRAP))
            addView(blurSeek, LinearLayout.LayoutParams(0, WRAP, 1f))
        }
        previewFrame.addView(
            cineControls,
            FrameLayout.LayoutParams(MATCH, WRAP, Gravity.BOTTOM)
                .apply {
                    bottomMargin = dp(52)
                    leftMargin = dp(8)
                    rightMargin = dp(8)
                }
        )

        countdownText = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 96f
            gravity = Gravity.CENTER
            visibility = View.GONE
        }
        previewFrame.addView(countdownText, FrameLayout.LayoutParams(MATCH, MATCH))

        lockLabel = TextView(this).apply {
            text = "TITIK FOKUS DIKUNCI"
            setTextColor(Color.BLACK)
            textSize = 12f
            setBackgroundColor(YELLOW)
            setPadding(dp(10), dp(4), dp(10), dp(4))
            visibility = View.GONE
        }
        previewFrame.addView(
            lockLabel,
            FrameLayout.LayoutParams(WRAP, WRAP, Gravity.TOP or Gravity.CENTER_HORIZONTAL)
                .apply { topMargin = dp(12) }
        )

        statusLabel = TextView(this).apply {
            setTextColor(Color.WHITE)
            textSize = 12f
            setBackgroundColor(Color.argb(120, 0, 0, 0))
            setPadding(dp(8), dp(4), dp(8), dp(4))
            visibility = View.GONE
        }
        previewFrame.addView(
            statusLabel,
            FrameLayout.LayoutParams(WRAP, WRAP, Gravity.TOP or Gravity.START)
                .apply {
                    topMargin = dp(12)
                    leftMargin = dp(12)
                }
        )

        recTimer = TextView(this).apply {
            text = "00:00"
            setTextColor(Color.WHITE)
            textSize = 14f
            setBackgroundColor(RED)
            setPadding(dp(10), dp(4), dp(10), dp(4))
            visibility = View.GONE
        }
        previewFrame.addView(
            recTimer,
            FrameLayout.LayoutParams(WRAP, WRAP, Gravity.TOP or Gravity.END)
                .apply {
                    topMargin = dp(12)
                    rightMargin = dp(12)
                }
        )
        root.addView(previewFrame, LinearLayout.LayoutParams(MATCH, photoPreviewHeight))

        // Bar bawah
        bottomBar = FrameLayout(this)

        val modeRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER
        }
        modePhoto = TextView(this).apply {
            text = "FOTO"
            textSize = 13f
            setPadding(dp(14), dp(6), dp(14), dp(6))
            setOnClickListener { setMode(0) }
        }
        modeVideo = TextView(this).apply {
            text = "VIDEO"
            textSize = 13f
            setPadding(dp(14), dp(6), dp(14), dp(6))
            setOnClickListener { setMode(1) }
        }
        modeCinema = TextView(this).apply {
            text = "SINEMA"
            textSize = 13f
            setPadding(dp(14), dp(6), dp(14), dp(6))
            setOnClickListener { setMode(2) }
            setOnLongClickListener {
                glProcessor.debugMask = !glProcessor.debugMask
                Toast.makeText(
                    this@MainActivity,
                    if (glProcessor.debugMask) "Mode lihat masker: nyala (putih = tajam)" else "Mode lihat masker: mati",
                    Toast.LENGTH_SHORT
                ).show()
                true
            }
        }
        modeRow.addView(modePhoto)
        modeRow.addView(modeVideo)
        modeRow.addView(modeCinema)
        bottomBar.addView(
            modeRow,
            FrameLayout.LayoutParams(WRAP, WRAP, Gravity.TOP or Gravity.CENTER_HORIZONTAL)
                .apply { topMargin = dp(6) }
        )

        shutter = ShutterView(this).apply { setOnClickListener { onShutterClick() } }
        bottomBar.addView(shutter, FrameLayout.LayoutParams(dp(78), dp(78), Gravity.CENTER))

        thumbnail = ImageView(this).apply {
            scaleType = ImageView.ScaleType.CENTER_CROP
            setBackgroundColor(Color.DKGRAY)
            setOnClickListener { openLast() }
        }
        bottomBar.addView(
            thumbnail,
            FrameLayout.LayoutParams(dp(56), dp(56), Gravity.START or Gravity.CENTER_VERTICAL)
                .apply { leftMargin = dp(32) }
        )

        sideButton = TextView(this).apply {
            text = "Putar"
            setTextColor(Color.WHITE)
            textSize = 14f
            gravity = Gravity.CENTER
            setPadding(dp(16), dp(12), dp(16), dp(12))
            setBackgroundColor(Color.argb(90, 255, 255, 255))
            setOnClickListener { onSideClick() }
        }
        bottomBar.addView(
            sideButton,
            FrameLayout.LayoutParams(WRAP, WRAP, Gravity.END or Gravity.CENTER_VERTICAL)
                .apply { rightMargin = dp(32) }
        )
        root.addView(bottomBar, LinearLayout.LayoutParams(MATCH, 0, 1f))

        return root
    }

    /** Menyesuaikan tata letak dan tombol sesuai mode foto / video. */
    private fun applyModeUi() {
        if (videoMode) {
            previewFrame.layoutParams = LinearLayout.LayoutParams(MATCH, 0, 1f)
            bottomBar.layoutParams = LinearLayout.LayoutParams(MATCH, dp(170))
            previewView.scaleType = PreviewView.ScaleType.FIT_CENTER
            // Mode video: preview lebih ringan agar perekaman tidak berebut sumber daya
            previewView.implementationMode = PreviewView.ImplementationMode.PERFORMANCE
        } else {
            previewFrame.layoutParams = LinearLayout.LayoutParams(MATCH, photoPreviewHeight)
            bottomBar.layoutParams = LinearLayout.LayoutParams(MATCH, 0, 1f)
            previewView.scaleType = PreviewView.ScaleType.FILL_CENTER
            previewView.implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
        topBar2.visibility = if (videoMode) View.VISIBLE else View.GONE
        modePhoto.setTextColor(if (!videoMode) YELLOW else Color.WHITE)
        modeVideo.setTextColor(if (videoMode && !cinematicOn) YELLOW else Color.WHITE)
        modeCinema.setTextColor(if (cinematicOn) YELLOW else Color.WHITE)
        cineControls.visibility = if (cinematicOn) View.VISIBLE else View.GONE
        shutter.state = if (videoMode) ShutterView.VIDEO else ShutterView.PHOTO
        updateSideButton()
    }

    private fun updateLabels() {
        val hasFlash = camera?.cameraInfo?.hasFlashUnit() ?: true
        if (videoMode) {
            flashButton.text = if (hasFlash) "Senter: ${if (torchOn) "Nyala" else "Mati"}" else "Senter: -"
        } else {
            flashButton.text = if (hasFlash) "Flash: ${flashNames[flashIndex]}" else "Flash: -"
        }
        flashButton.alpha = if (hasFlash) 1f else 0.4f
        timerButton.text = "Timer: ${timerNames[timerIndex]}"
        gridButton.text = "Grid: ${if (gridOn) "Nyala" else "Mati"}"
        gradeButton.text = when {
            !gradeOn -> "Warna: Asli"
            videoMode && logOn && lutOn && glOn -> "Warna: Log+LUT"
            videoMode && logOn -> "Warna: Log"
            else -> "Warna: iPhone"
        }
        qualityButton.text = "Video: ${qualityName(qualityChosen)}"
        stabButton.text = "Stabil: ${if (stabilizationOn) "Nyala" else "Mati"}"
        fpsButton.text = "FPS: $fpsChosen"
        glButton.text = "GL: ${if (glOn) "Nyala" else "Mati"}"
    }

    private fun updateSideButton() {
        sideButton.text = when {
            recording == null -> "Putar"
            paused -> "Lanjut"
            else -> "Jeda"
        }
    }

    private fun updateStatus() {
        if (pending > 0) {
            statusLabel.text = "Memproses $pending foto..."
            statusLabel.visibility = View.VISIBLE
        } else {
            statusLabel.visibility = View.GONE
        }
    }

    private fun qualityName(q: Quality): String = when (q) {
        Quality.UHD -> "4K"
        Quality.FHD -> "1080p"
        Quality.HD -> "720p"
        Quality.SD -> "480p"
        else -> "Auto"
    }

    private fun cycleFlash() {
        val cam = camera ?: return
        if (!cam.cameraInfo.hasFlashUnit()) return
        if (videoMode) {
            torchOn = !torchOn
            cam.cameraControl.enableTorch(torchOn)
        } else {
            flashIndex = (flashIndex + 1) % flashModes.size
            imageCapture?.flashMode = flashModes[flashIndex]
        }
        updateLabels()
    }

    private fun cycleTimer() {
        timerIndex = (timerIndex + 1) % timerValues.size
        updateLabels()
    }

    private fun toggleGrid() {
        gridOn = !gridOn
        gridOverlay.visibility = if (gridOn) View.VISIBLE else View.GONE
        updateLabels()
    }

    private fun toggleGrade() {
        if (recording != null) return
        if (videoMode) {
            // Video: iPhone -> Log -> Asli -> iPhone
            // Video: Asli -> iPhone -> Log -> Log+LUT -> Asli
            when {
                !gradeOn -> {
                    gradeOn = true
                    logOn = false
                    lutOn = false
                }
                !logOn -> {
                    logOn = true
                    lutOn = false
                }
                !lutOn -> {
                    if (lutLoaded) {
                        lutOn = true
                        glOn = true
                    } else {
                        Toast.makeText(this, "Pilih file LUT .cube dari penyimpanan HP", Toast.LENGTH_LONG).show()
                        lutPicker.launch(arrayOf("*/*"))
                        return
                    }
                }
                else -> {
                    lutOn = false
                    logOn = false
                    gradeOn = false
                }
            }
            updateLabels()
            bindUseCases()
        } else {
            gradeOn = !gradeOn
            logOn = false
            lutOn = false
            updateLabels()
        }
    }

    private fun cycleQuality() {
        if (recording != null) return
        val index = qualityOptions.indexOf(qualityChosen)
        qualityChosen = qualityOptions[(index + 1) % qualityOptions.size]
        updateLabels()
        bindUseCases()
    }

    /** Membaca file LUT 3D (.cube) dan mengirimnya ke GPU. */
    private fun importLut(uri: Uri) {
        processExecutor.execute {
            var size = 0
            var data: FloatArray? = null
            var idx = 0
            var ok = true
            try {
                contentResolver.openInputStream(uri)?.bufferedReader()?.useLines { lines ->
                    for (raw in lines) {
                        val line = raw.trim()
                        if (line.isEmpty() || line.startsWith("#")) continue
                        if (line.startsWith("LUT_3D_SIZE")) {
                            size = line.split(Regex("\\s+"))[1].toInt()
                            data = FloatArray(size * size * size * 3)
                            continue
                        }
                        if (line[0].isLetter()) continue
                        val d = data ?: continue
                        val parts = line.split(Regex("\\s+"))
                        if (parts.size < 3 || idx + 3 > d.size) continue
                        d[idx++] = parts[0].toFloat()
                        d[idx++] = parts[1].toFloat()
                        d[idx++] = parts[2].toFloat()
                    }
                }
            } catch (e: Exception) {
                ok = false
            }
            val d = data
            if (!ok || d == null || size < 2 || idx != d.size) {
                runOnUiThread {
                    Toast.makeText(this, "File LUT tidak valid (butuh format .cube 3D)", Toast.LENGTH_LONG).show()
                }
                return@execute
            }
            // Susun ke tekstur: lebar N*N, tinggi N; posisi (x = biru*N + merah, y = hijau)
            val out = ByteArray(size * size * size * 3)
            for (b in 0 until size) {
                for (g in 0 until size) {
                    for (r in 0 until size) {
                        val src = ((b * size + g) * size + r) * 3
                        val dst = (g * size * size + b * size + r) * 3
                        for (k in 0..2) {
                            out[dst + k] = (d[src + k].coerceIn(0f, 1f) * 255f + 0.5f).toInt().toByte()
                        }
                    }
                }
            }
            glProcessor.setLut(out, size)
            runOnUiThread {
                lutLoaded = true
                lutOn = true
                glOn = true
                gradeOn = true
                logOn = true
                updateLabels()
                bindUseCases()
                Toast.makeText(this, "LUT dimuat (ukuran $size)", Toast.LENGTH_SHORT).show()
            }
        }
    }

    /** Menyalin daftar kunci kamera milik vendor ke clipboard (untuk mencari kunci stabilisasi). */
    private fun dumpCameraKeys() {
        val cam = camera ?: return
        try {
            val id = Camera2CameraInfo.from(cam.cameraInfo).cameraId
            val manager = getSystemService(Context.CAMERA_SERVICE) as android.hardware.camera2.CameraManager
            val ch = manager.getCameraCharacteristics(id)
            val sb = StringBuilder()
            sb.append("Kamera ").append(id).append(' ')
                .append(android.os.Build.MANUFACTURER).append(' ')
                .append(android.os.Build.MODEL).append(" Android ")
                .append(android.os.Build.VERSION.RELEASE).append('\n')
            sb.append("== kunci permintaan (vendor) ==\n")
            for (k in ch.availableCaptureRequestKeys) {
                if (!k.name.startsWith("android.")) sb.append(k.name).append('\n')
            }
            sb.append("== karakteristik (vendor) ==\n")
            for (k in ch.keys) {
                if (!k.name.startsWith("android.")) sb.append(k.name).append('\n')
            }
            val modes = ch.get(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES)
            sb.append("== mode stabilisasi standar ==\n").append(modes?.joinToString(",") ?: "-").append('\n')
            val cm = getSystemService(Context.CLIPBOARD_SERVICE) as android.content.ClipboardManager
            cm.setPrimaryClip(android.content.ClipData.newPlainText("diagnosa kamera", sb.toString()))
            Toast.makeText(this, "Diagnosa kamera disalin, tempel ke chat", Toast.LENGTH_LONG).show()
        } catch (e: Exception) {
            Toast.makeText(this, "Diagnosa gagal: ${e.message}", Toast.LENGTH_LONG).show()
        }
    }

    private fun toggleGl() {
        if (recording != null) return
        if (cinematicOn) {
            Toast.makeText(this, "Mode Sinema memakai GL, tidak bisa dimatikan", Toast.LENGTH_SHORT).show()
            return
        }
        glOn = !glOn
        updateLabels()
        bindUseCases()
    }

    private fun engineName(): String = when (engineMode) {
        1 -> "Mesin: Akurat"
        2 -> "Mesin: Kedalaman"
        else -> "Mesin: Cepat"
    }

    private fun toggleEngine() {
        engineMode = (engineMode + 1) % 3
        glProcessor.engine = engineMode
        engineButton.text = engineName()
        when (engineMode) {
            1 -> Toast.makeText(
                this,
                "Akurat: mengenali orang dan benda. Pertama kali butuh internet untuk mengunduh model.",
                Toast.LENGTH_LONG
            ).show()
            2 -> {
                val hasModel = java.io.File(filesDir, "midas.tflite").exists() ||
                    (assets.list("")?.contains("midas.tflite") == true)
                if (hasModel) {
                    Toast.makeText(
                        this,
                        "Kedalaman (MiDaS): blur bertingkat menurut jarak, ketuk layar untuk memilih titik fokus. Berat, bisa lambat.",
                        Toast.LENGTH_LONG
                    ).show()
                } else {
                    Toast.makeText(this, "Pilih file model MiDaS (.tflite) dari penyimpanan HP", Toast.LENGTH_LONG).show()
                    modelPicker.launch(arrayOf("*/*"))
                }
            }
            else -> {}
        }
    }

    private fun cycleFps() {
        if (recording != null) return
        val index = fpsOptions.indexOf(fpsChosen)
        fpsChosen = fpsOptions[(index + 1) % fpsOptions.size]
        updateLabels()
        bindUseCases()
    }

    private fun updateEisLabel() {
        if (!videoMode) return
        val lines = ArrayList<String>()
        when {
            !stabilizationOn -> lines.add("Stabilisasi: dimatikan")
            eisState == -1 -> {}
            eisState == CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_ON -> lines.add("Stabilisasi: aktif")
            eisSupported == false -> lines.add("Stabilisasi: tidak disediakan HP")
            else -> lines.add("Stabilisasi: tidak aktif di mode ini")
        }
        val gradeName = if (logOn) "Log" else "iPhone"
        when {
            !gradeOn -> lines.add("Warna: asli")
            glOn -> lines.add("Warna $gradeName (GL): aktif")
            toneSupported != true -> lines.add("Warna $gradeName: tidak didukung HP (video warna asli)")
            toneState == -1 -> {}
            toneState == CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE -> lines.add("Warna $gradeName: aktif")
            else -> lines.add("Warna $gradeName: tidak diterapkan HP")
        }
        lines.add("OIS (optik): ${if (oisSupported) "ada" else "tidak ada"}")
        if (cinematicOn) lines.add("Sinema: orang otomatis, tahan layar = kunci objek (tahan tulisan SINEMA = lihat masker)")
        if (fpsActual > 0) lines.add("FPS aktual: sekitar $fpsActual")
        lines.add("FPS yang dilaporkan HP: $fpsInfo")
        statusLabel.text = lines.joinToString("\n")
        statusLabel.visibility = View.VISIBLE
    }

    /**
     * Kurva "flat" untuk ISP kamera, dikerjakan di ruang gamma sRGB (sama seperti mode iPhone)
     * supaya warna tidak bergeser: kontras diturunkan, hitam sedikit diangkat, highlight dilunakkan.
     */
    private fun buildLogCurve(n: Int): TonemapCurve {
        val pts = FloatArray(n * 2)
        val black = 0.07f
        val range = 0.86f
        val knee = 0.8f
        for (i in 0 until n) {
            val t = i / (n - 1).toFloat()
            val x = t * t
            val enc = if (x <= 0.0031308f) {
                12.92f * x
            } else {
                1.055f * Math.pow(x.toDouble(), 1.0 / 2.4).toFloat() - 0.055f
            }
            val srgb = enc.coerceIn(0f, 1f)
            val soft = if (srgb < knee) srgb else knee + (srgb - knee) * 0.6f
            pts[i * 2] = x
            pts[i * 2 + 1] = (black + range * soft).coerceIn(0f, 1f)
        }
        return TonemapCurve(pts, pts, pts)
    }

    /** Kurva nada iPhone untuk ISP kamera: sRGB lalu kurva Grading.tone (bayangan terangkat, kontras tengah). */
    private fun buildToneCurve(n: Int): TonemapCurve {
        val pts = FloatArray(n * 2)
        for (i in 0 until n) {
            val t = i / (n - 1).toFloat()
            val x = t * t
            val srgb = if (x <= 0.0031308f) {
                12.92f * x
            } else {
                1.055f * Math.pow(x.toDouble(), 1.0 / 2.4).toFloat() - 0.055f
            }
            val y = Grading.tone(srgb.coerceIn(0f, 1f)).coerceIn(0f, 1f)
            pts[i * 2] = x
            pts[i * 2 + 1] = y
        }
        return TonemapCurve(pts, pts, pts)
    }

    private fun toggleStabilization() {
        if (recording != null) return
        stabilizationOn = !stabilizationOn
        updateLabels()
        bindUseCases()
    }

    /** 0 = foto, 1 = video, 2 = sinema (video dengan blur latar). */
    private fun setMode(mode: Int) {
        if (recording != null) return
        val video = mode != 0
        val cine = mode == 2
        if (videoMode == video && cinematicOn == cine) return
        cancelCountdown()
        val wasCine = cinematicOn
        videoMode = video
        cinematicOn = cine
        if (cine) {
            glOn = true
        } else if (wasCine) {
            glOn = false
            glProcessor.clearSubject()
        }
        torchOn = false
        if (video && checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            audioPermissionLauncher.launch(Manifest.permission.RECORD_AUDIO)
        }
        applyModeUi()
        bindUseCases()
    }

    // ------------------------------------------------------------------
    // Kamera
    // ------------------------------------------------------------------

    private fun startCamera() {
        val future = ProcessCameraProvider.getInstance(this)
        future.addListener({
            provider = future.get()
            bindUseCases()
        }, mainExecutor)
    }

    private fun bindUseCases() {
        val cameraProvider = provider ?: return
        val selector = CameraSelector.Builder().requireLensFacing(lensFacing).build()
        val ratio = if (videoMode) AspectRatio.RATIO_16_9 else AspectRatio.RATIO_4_3

        val preview = Preview.Builder()
            .setTargetAspectRatio(ratio)
            .build()
            .also { it.setSurfaceProvider(previewView.surfaceProvider) }

        val useCases = ArrayList<UseCase>()
        useCases.add(preview)

        var newImageCapture: ImageCapture? = null
        var newVideoCapture: VideoCapture<Recorder>? = null

        if (videoMode) {
            val infos = selector.filter(cameraProvider.availableCameraInfos)
            val supported: List<Quality> = if (infos.isNotEmpty()) {
                QualitySelector.getSupportedQualities(infos[0])
            } else {
                emptyList()
            }
            val candidates = listOf(Quality.HD, Quality.FHD, Quality.UHD).filter { it in supported }
            qualityOptions = if (candidates.isEmpty()) listOf(Quality.FHD) else candidates
            if (!qualityOptions.contains(qualityChosen)) {
                qualityChosen = if (qualityOptions.contains(Quality.FHD)) Quality.FHD else qualityOptions.last()
            }

            if (cinematicOn) {
                // Cinematic: 1080p (atau 720p) dan 30 fps agar HP kuat memprosesnya
                if (qualityChosen == Quality.UHD) {
                    qualityChosen = if (qualityOptions.contains(Quality.FHD)) Quality.FHD else qualityOptions.first()
                }
                fpsChosen = 30
            }
            var can60 = false
            eisSupported = null
            oisSupported = false
            toneSupported = null
            toneState = -1
            fpsInfo = "-"
            val info0 = infos.firstOrNull()
            if (info0 != null) {
                try {
                    val c2 = Camera2CameraInfo.from(info0)
                    val ranges = c2.getCameraCharacteristic(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
                    can60 = ranges?.any { it.upper >= 60 } == true
                    val modes = c2.getCameraCharacteristic(CameraCharacteristics.CONTROL_AVAILABLE_VIDEO_STABILIZATION_MODES)
                    eisSupported = modes?.contains(CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_ON) == true
                    val oisModes = c2.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_AVAILABLE_OPTICAL_STABILIZATION)
                    oisSupported = oisModes?.contains(CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON) == true
                    val toneModes = c2.getCameraCharacteristic(CameraCharacteristics.TONEMAP_AVAILABLE_TONE_MAP_MODES)
                    val maxPts = c2.getCameraCharacteristic(CameraCharacteristics.TONEMAP_MAX_CURVE_POINTS) ?: 0
                    toneMaxPoints = maxPts
                    toneSupported = toneModes?.contains(CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE) == true && maxPts >= 16
                    fpsInfo = ranges?.joinToString(", ") { "${it.lower}-${it.upper}" } ?: "-"
                } catch (e: Exception) {
                    // abaikan: pakai 30 fps saja
                }
            }
            fpsOptions = if (qualityChosen != Quality.UHD) listOf(30, 60) else listOf(30)
            fpsActual = 0
            if (!fpsOptions.contains(fpsChosen)) fpsChosen = 30
            eisState = -1

            val baseBitrate = when (qualityChosen) {
                Quality.UHD -> 40_000_000
                Quality.FHD -> 14_000_000
                else -> 7_000_000
            }
            var targetBitrate = if (fpsChosen == 60) baseBitrate * 3 / 2 else baseBitrate
            if (gradeOn && logOn) targetBitrate = targetBitrate * 5 / 4
            val recorder = Recorder.Builder()
                .setAspectRatio(AspectRatio.RATIO_16_9)
                .setTargetVideoEncodingBitRate(targetBitrate)
                .setQualitySelector(
                    QualitySelector.from(
                        qualityChosen,
                        FallbackStrategy.lowerQualityOrHigherThan(Quality.SD)
                    )
                )
                .build()
            val vcBuilder = VideoCapture.Builder(recorder)
            val ext = Camera2Interop.Extender(vcBuilder)
            // Kunci frame rate (30 atau 60) supaya tidak turun sendiri saat cahaya redup
            vcBuilder.setTargetFrameRate(android.util.Range(fpsChosen, fpsChosen))
            // Paksa juga lewat Camera2 (sebagian HP menerima 60 fps walau tidak ada di daftar resmi)
            ext.setCaptureRequestOption(
                CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE,
                android.util.Range(fpsChosen, fpsChosen)
            )
            ext.setSessionCaptureCallback(object : CameraCaptureSession.CaptureCallback() {
                override fun onCaptureCompleted(
                    session: CameraCaptureSession,
                    request: CaptureRequest,
                    result: TotalCaptureResult
                ) {
                    val stab = result.get(CaptureResult.CONTROL_VIDEO_STABILIZATION_MODE) ?: 0
                    val tone = result.get(CaptureResult.TONEMAP_MODE) ?: -1
                    val dur = result.get(CaptureResult.SENSOR_FRAME_DURATION) ?: 0L
                    val fpsNow = if (dur > 0L) (Math.round(1_000_000_000.0 / dur / 5.0) * 5).toInt() else 0
                    if (stab != eisState || tone != toneState || fpsNow != fpsActual) {
                        eisState = stab
                        toneState = tone
                        fpsActual = fpsNow
                        runOnUiThread { updateEisLabel() }
                    }
                }
            })
            if (stabilizationOn) {
                ext.setCaptureRequestOption(
                    CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE,
                    CaptureRequest.CONTROL_VIDEO_STABILIZATION_MODE_ON
                )
            }
            if (stabilizationOn && oisSupported) {
                ext.setCaptureRequestOption(
                    CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE,
                    CaptureRequest.LENS_OPTICAL_STABILIZATION_MODE_ON
                )
            }
            if (gradeOn && toneSupported == true && !glOn) {
                val points = min(toneMaxPoints, 64)
                ext.setCaptureRequestOption(
                    CaptureRequest.TONEMAP_MODE,
                    CaptureRequest.TONEMAP_MODE_CONTRAST_CURVE
                )
                ext.setCaptureRequestOption(
                    CaptureRequest.TONEMAP_CURVE,
                    if (logOn) buildLogCurve(points) else buildToneCurve(points)
                )
            }
            val vc = vcBuilder.build()
            newVideoCapture = vc
            useCases.add(vc)
        } else {
            val capture = ImageCapture.Builder()
                .setCaptureMode(ImageCapture.CAPTURE_MODE_MAXIMIZE_QUALITY)
                .setTargetAspectRatio(AspectRatio.RATIO_4_3)
                .setFlashMode(flashModes[flashIndex])
                .build()
            newImageCapture = capture
            useCases.add(capture)
        }

        try {
            cameraProvider.unbindAll()
            val boundCamera = if (videoMode && glOn) {
                glProcessor.cinematic = cinematicOn
                glProcessor.lutEnabled = gradeOn && logOn && lutOn
                glProcessor.blurStrength = blurPercent / 100f
                glProcessor.engine = engineMode
                glProcessor.onNote = { note ->
                    runOnUiThread { Toast.makeText(this, note, Toast.LENGTH_LONG).show() }
                }
                glProcessor.mode = when {
                    !gradeOn -> GlVideoProcessor.MODE_OFF
                    logOn -> GlVideoProcessor.MODE_LOG
                    else -> GlVideoProcessor.MODE_IPHONE
                }
                val groupBuilder = UseCaseGroup.Builder()
                for (useCase in useCases) groupBuilder.addUseCase(useCase)
                groupBuilder.addEffect(
                    GlVideoEffect(glProcessor) { error ->
                        runOnUiThread {
                            Toast.makeText(this, "Pemrosesan GL bermasalah: ${error.message}", Toast.LENGTH_LONG).show()
                        }
                    }
                )
                cameraProvider.bindToLifecycle(this, selector, groupBuilder.build())
            } else {
                cameraProvider.bindToLifecycle(this, selector, *useCases.toTypedArray())
            }
            camera = boundCamera
            imageCapture = newImageCapture
            videoCapture = newVideoCapture

            zoomLive?.removeObserver(zoomObserver)
            zoomLive = boundCamera.cameraInfo.zoomState
            zoomLive?.observe(this, zoomObserver)

            camStateLive?.removeObserver(camStateObserver)
            camStateLive = boundCamera.cameraInfo.cameraState
            camStateLive?.observe(this, camStateObserver)

            if (!boundCamera.cameraInfo.hasFlashUnit()) {
                newImageCapture?.flashMode = ImageCapture.FLASH_MODE_OFF
            }
            lockLabel.visibility = View.GONE
            if (glOn) glProcessor.clearSubject()
            focusRing.clear()
            updateLabels()
            if (videoMode) updateEisLabel() else updateStatus()
        } catch (e: Exception) {
            Toast.makeText(this, "Gagal membuka kamera: ${e.message}", Toast.LENGTH_LONG).show()
            if (videoMode && glOn) {
                cinematicOn = false
                applyModeUi()
                // Mode GL gagal dibuka: kembali ke jalur biasa
                glOn = false
                Toast.makeText(this, "Mode GL tidak bisa dibuka di HP ini, kembali ke mode biasa", Toast.LENGTH_LONG).show()
                updateLabels()
                bindUseCases()
                return
            }
            if (videoMode && fpsChosen == 60) {
                // 60 fps tidak didukung kombinasi ini: kembali ke 30 fps
                fpsChosen = 30
                updateLabels()
                bindUseCases()
                return
            }
            if (videoMode) {
                // Kembali ke mode foto bila mode video tidak bisa dibuka
                videoMode = false
                applyModeUi()
                bindUseCases()
            }
        }
    }

    private fun flipCamera() {
        cancelCountdown()
        lensFacing = if (lensFacing == CameraSelector.LENS_FACING_BACK) {
            CameraSelector.LENS_FACING_FRONT
        } else {
            CameraSelector.LENS_FACING_BACK
        }
        torchOn = false
        bindUseCases()
    }

    private fun onSideClick() {
        if (recording != null) togglePause() else flipCamera()
    }

    private fun toggleQuickZoom() {
        val cam = camera ?: return
        val state = cam.cameraInfo.zoomState.value ?: return
        val target = if (state.zoomRatio < 1.5f) 2f else 1f
        cam.cameraControl.setZoomRatio(min(max(target, state.minZoomRatio), state.maxZoomRatio))
    }

    private fun setupPreviewTouch() {
        val scaleDetector = ScaleGestureDetector(
            this,
            object : ScaleGestureDetector.SimpleOnScaleGestureListener() {
                override fun onScale(detector: ScaleGestureDetector): Boolean {
                    val cam = camera ?: return true
                    val state = cam.cameraInfo.zoomState.value ?: return true
                    val target = state.zoomRatio * detector.scaleFactor
                    cam.cameraControl.setZoomRatio(
                        min(max(target, state.minZoomRatio), state.maxZoomRatio)
                    )
                    return true
                }
            }
        )
        val gestureDetector = GestureDetector(
            this,
            object : GestureDetector.SimpleOnGestureListener() {
                override fun onDown(e: MotionEvent): Boolean = true

                override fun onSingleTapUp(e: MotionEvent): Boolean {
                    focusAt(e.x, e.y, false)
                    return true
                }

                override fun onLongPress(e: MotionEvent) {
                    focusAt(e.x, e.y, true)
                }
            }
        )
        previewView.setOnTouchListener { _, event ->
            scaleDetector.onTouchEvent(event)
            if (!scaleDetector.isInProgress) gestureDetector.onTouchEvent(event)
            true
        }
    }

    private fun focusAt(x: Float, y: Float, lock: Boolean) {
        val cam = camera ?: return
        val point = previewView.meteringPointFactory.createPoint(x, y)
        val builder = FocusMeteringAction.Builder(
            point,
            FocusMeteringAction.FLAG_AF or FocusMeteringAction.FLAG_AE
        )
        if (lock) {
            builder.disableAutoCancel()
        } else {
            builder.setAutoCancelDuration(3, TimeUnit.SECONDS)
        }
        cam.cameraControl.startFocusAndMetering(builder.build())
        focusRing.show(x, y, lock)
        lockLabel.visibility = if (lock) View.VISIBLE else View.GONE
        if (videoMode && cinematicOn && glOn) {
            val pw = previewView.width.toFloat()
            val ph = previewView.height.toFloat()
            val contentW = min(pw, ph * 9f / 16f)
            val contentH = contentW * 16f / 9f
            val offX = (pw - contentW) / 2f
            val offY = (ph - contentH) / 2f
            val u = ((x - offX) / contentW).coerceIn(0f, 1f)
            val v = ((y - offY) / contentH).coerceIn(0f, 1f)
            if (engineMode == 2) {
                // Mesin kedalaman: titik yang disentuh menjadi bidang fokus
                glProcessor.setFocus(u, v)
                lockLabel.text = "FOKUS KEDALAMAN DIKUNCI"
            } else if (lock) {
                // Tahan layar: objek di titik ini tetap tajam, sisanya diburamkan
                glProcessor.setSubject(u, v)
                lockLabel.text = "OBJEK DIKUNCI (SINEMA)"
            } else {
                glProcessor.clearSubject()
                lockLabel.text = "TITIK FOKUS DIKUNCI"
            }
        }
    }

    // ------------------------------------------------------------------
    // Tombol rana, timer
    // ------------------------------------------------------------------

    private fun cancelCountdown(): Boolean {
        val cd = countDown ?: return false
        cd.cancel()
        countDown = null
        countdownText.visibility = View.GONE
        return true
    }

    private fun startCountdown(seconds: Int, onDone: () -> Unit) {
        countdownText.visibility = View.VISIBLE
        countDown = object : CountDownTimer(seconds * 1000L, 1000L) {
            override fun onTick(millisUntilFinished: Long) {
                countdownText.text = ((millisUntilFinished + 999L) / 1000L).toString()
            }

            override fun onFinish() {
                countdownText.visibility = View.GONE
                countDown = null
                onDone()
            }
        }.start()
    }

    private fun onShutterClick() {
        if (videoMode) {
            if (recording != null) {
                stopRecording()
                return
            }
            if (videoCapture == null) return
            if (cancelCountdown()) return
            val seconds = timerValues[timerIndex]
            if (seconds == 0) startRecording() else startCountdown(seconds) { startRecording() }
        } else {
            if (imageCapture == null) return
            if (cancelCountdown()) return
            val seconds = timerValues[timerIndex]
            if (seconds == 0) capture() else startCountdown(seconds) { capture() }
        }
    }

    // ------------------------------------------------------------------
    // Foto
    // ------------------------------------------------------------------

    private fun capture() {
        val ic = imageCapture ?: return
        val grade = gradeOn
        ic.takePicture(
            cameraExecutor,
            object : ImageCapture.OnImageCapturedCallback() {
                override fun onCaptureSuccess(image: ImageProxy) {
                    val rotation = image.imageInfo.rotationDegrees
                    val bytes = try {
                        val buffer = image.planes[0].buffer
                        val data = ByteArray(buffer.remaining())
                        buffer.get(data)
                        data
                    } finally {
                        image.close()
                    }
                    runOnUiThread {
                        pending++
                        updateStatus()
                    }
                    processExecutor.execute { processAndSave(bytes, rotation, grade) }
                }

                override fun onError(exception: ImageCaptureException) {
                    runOnUiThread {
                        Toast.makeText(
                            this@MainActivity,
                            "Gagal mengambil foto: ${exception.message}",
                            Toast.LENGTH_LONG
                        ).show()
                    }
                }
            }
        )
    }

    private fun processAndSave(bytes: ByteArray, rotation: Int, grade: Boolean) {
        var source: Bitmap? = null
        var output: Bitmap? = null
        var savedUri: Uri? = null
        var thumb: Bitmap? = null
        var error: String? = null

        try {
            val options = BitmapFactory.Options().apply { inMutable = true }
            val decoded = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, options)
                ?: throw IllegalStateException("foto tidak bisa dibaca")
            source = decoded

            if (grade) Grading.process(decoded)

            val result = if (rotation != 0) {
                val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
                Bitmap.createBitmap(decoded, 0, 0, decoded.width, decoded.height, matrix, true)
            } else {
                decoded
            }
            output = result

            savedUri = saveBitmap(result)

            val ratio = 160f / max(result.width, result.height).toFloat()
            thumb = Bitmap.createScaledBitmap(
                result,
                max(1, (result.width * ratio).toInt()),
                max(1, (result.height * ratio).toInt()),
                true
            )
        } catch (t: Throwable) {
            error = t.message ?: t.javaClass.simpleName
        } finally {
            val out = output
            val src = source
            if (out != null && out !== src) out.recycle()
            src?.recycle()
        }

        val uri = savedUri
        val thumbBitmap = thumb
        val message = error
        runOnUiThread {
            pending = max(0, pending - 1)
            updateStatus()
            if (uri != null) {
                lastUri = uri
                lastIsVideo = false
                if (thumbBitmap != null) thumbnail.setImageBitmap(thumbBitmap)
            } else {
                Toast.makeText(
                    this,
                    "Gagal menyimpan foto: ${message ?: "tidak diketahui"}",
                    Toast.LENGTH_LONG
                ).show()
            }
        }
    }

    private fun saveBitmap(bitmap: Bitmap): Uri? {
        val name = "CAM_" +
            SimpleDateFormat("yyyyMMdd_HHmmss_SSS", Locale.US).format(Date()) + ".jpg"
        val values = ContentValues().apply {
            put(MediaStore.Images.Media.DISPLAY_NAME, name)
            put(MediaStore.Images.Media.MIME_TYPE, "image/jpeg")
            put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/CamProjek")
            put(MediaStore.Images.Media.IS_PENDING, 1)
        }
        val resolver = contentResolver
        val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
            ?: return null

        val ok = try {
            resolver.openOutputStream(uri)?.use { out ->
                bitmap.compress(Bitmap.CompressFormat.JPEG, 95, out)
            } ?: false
        } catch (e: Exception) {
            false
        }
        if (!ok) {
            resolver.delete(uri, null, null)
            return null
        }

        values.clear()
        values.put(MediaStore.Images.Media.IS_PENDING, 0)
        resolver.update(uri, values, null, null)
        return uri
    }

    // ------------------------------------------------------------------
    // Video
    // ------------------------------------------------------------------

    private fun startRecording(allowAudio: Boolean = true) {
        val vc = videoCapture ?: return
        val name = "VID_" + SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
        val dir = getExternalFilesDir(Environment.DIRECTORY_MOVIES) ?: cacheDir
        dir.mkdirs()
        val file = File(dir, "$name.mp4")
        currentVideoFile = file
        val outputOptions = FileOutputOptions.Builder(file).build()

        var pendingRecording = vc.output.prepareRecording(this, outputOptions)
        recordingHasAudio = false
        if (allowAudio &&
            checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        ) {
            pendingRecording = pendingRecording.withAudioEnabled()
            recordingHasAudio = true
        }
        paused = false
        recording = pendingRecording.start(mainExecutor) { event -> onVideoEvent(event) }
        shutter.state = ShutterView.RECORDING
        recTimer.text = "00:00"
        recTimer.visibility = View.VISIBLE
        updateSideButton()
    }

    private fun stopRecording() {
        recording?.stop()
    }

    private fun togglePause() {
        val rec = recording ?: return
        if (paused) {
            rec.resume()
            paused = false
        } else {
            rec.pause()
            paused = true
        }
        updateSideButton()
    }

    private fun onVideoEvent(event: VideoRecordEvent) {
        when (event) {
            is VideoRecordEvent.Status -> {
                val seconds = event.recordingStats.recordedDurationNanos / 1_000_000_000L
                recTimer.text = String.format(Locale.US, "%02d:%02d", seconds / 60, seconds % 60)
            }
            is VideoRecordEvent.Finalize -> {
                recording = null
                paused = false
                shutter.state = if (videoMode) ShutterView.VIDEO else ShutterView.PHOTO
                recTimer.visibility = View.GONE
                updateSideButton()
                if (event.hasError() &&
                    event.error == VideoRecordEvent.Finalize.ERROR_ENCODING_FAILED &&
                    recordingHasAudio && !audioRetried
                ) {
                    // Encoder gagal: coba lagi sekali tanpa suara
                    audioRetried = true
                    Toast.makeText(this, "Encoder gagal, mencoba lagi tanpa suara", Toast.LENGTH_SHORT).show()
                    startRecording(allowAudio = false)
                } else if (event.hasError()) {
                    audioRetried = false
                    currentVideoFile?.delete()
                    val detail = "kode ${event.error}, penyebab: " +
                        (event.cause?.let { it.javaClass.simpleName + ": " + it.message } ?: "tidak ada") +
                        ", kualitas: ${qualityName(qualityChosen)}, stabil: $stabilizationOn" +
                        ", ${android.os.Build.MANUFACTURER} ${android.os.Build.MODEL} Android ${android.os.Build.VERSION.RELEASE}"
                    try {
                        val cm = getSystemService(Context.CLIPBOARD_SERVICE) as android.content.ClipboardManager
                        cm.setPrimaryClip(android.content.ClipData.newPlainText("error video", detail))
                    } catch (_: Exception) {
                    }
                    Toast.makeText(
                        this,
                        "Perekaman berhenti ($detail). Teks error sudah disalin, tempel ke chat.",
                        Toast.LENGTH_LONG
                    ).show()
                } else {
                    audioRetried = false
                    val file = currentVideoFile
                    if (file != null && file.exists()) saveVideoToGallery(file)
                }
            }
            else -> {}
        }
    }

    private fun saveVideoToGallery(file: File) {
        processExecutor.execute {
            var resultUri: Uri? = null
            var failure: String? = null
            try {
                val values = ContentValues().apply {
                    put(MediaStore.Video.Media.DISPLAY_NAME, file.name)
                    put(MediaStore.Video.Media.MIME_TYPE, "video/mp4")
                    put(MediaStore.Video.Media.RELATIVE_PATH, "Movies/CamProjek")
                    put(MediaStore.Video.Media.IS_PENDING, 1)
                }
                val resolver = contentResolver
                val uri = resolver.insert(MediaStore.Video.Media.EXTERNAL_CONTENT_URI, values)
                    ?: throw java.io.IOException("Gagal membuat entri galeri")
                resolver.openOutputStream(uri)?.use { out ->
                    file.inputStream().use { input -> input.copyTo(out) }
                } ?: throw java.io.IOException("Gagal membuka tujuan galeri")
                val done = ContentValues().apply { put(MediaStore.Video.Media.IS_PENDING, 0) }
                resolver.update(uri, done, null, null)
                file.delete()
                resultUri = uri
            } catch (e: Exception) {
                failure = e.javaClass.simpleName + ": " + e.message
            }
            val uriFinal = resultUri
            val failFinal = failure
            runOnUiThread {
                if (uriFinal != null) {
                    lastUri = uriFinal
                    lastIsVideo = true
                    loadVideoThumbnail(uriFinal)
                    Toast.makeText(this, "Video tersimpan di Movies/CamProjek", Toast.LENGTH_SHORT).show()
                } else {
                    Toast.makeText(
                        this,
                        "Video terekam tapi gagal disalin ke galeri ($failFinal). File ada di: ${file.absolutePath}",
                        Toast.LENGTH_LONG
                    ).show()
                }
            }
        }
    }

    private fun loadVideoThumbnail(uri: Uri) {
        processExecutor.execute {
            val bitmap = try {
                contentResolver.loadThumbnail(uri, Size(160, 160), null)
            } catch (e: Exception) {
                null
            }
            if (bitmap != null) {
                runOnUiThread { thumbnail.setImageBitmap(bitmap) }
            }
        }
    }

    private fun openLast() {
        val uri = lastUri ?: return
        val mime = if (lastIsVideo) "video/mp4" else "image/jpeg"
        try {
            startActivity(
                Intent(Intent.ACTION_VIEW)
                    .setDataAndType(uri, mime)
                    .addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            )
        } catch (e: Exception) {
            Toast.makeText(this, "Tidak ada aplikasi galeri", Toast.LENGTH_SHORT).show()
        }
    }

    // ------------------------------------------------------------------
    // Sensor level
    // ------------------------------------------------------------------

    override fun onSensorChanged(event: SensorEvent) {
        gx = gx * 0.8f + event.values[0] * 0.2f
        gy = gy * 0.8f + event.values[1] * 0.2f
        gz = gz * 0.8f + event.values[2] * 0.2f

        val tilt = Math.toDegrees(atan2(-gx.toDouble(), gy.toDouble())).toFloat()
        val base = Math.round(tilt / 90f) * 90f
        val offAxis = abs(tilt - base)
        levelView.update(tilt, abs(gz) < 5f && offAxis < 12f)
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
}
