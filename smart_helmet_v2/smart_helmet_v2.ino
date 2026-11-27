// ================================================================
//  SMART HELMET - ACCIDENT DETECTION  v2.0
//  ESP32 + MPU6050 + SW-420 + LED + BUZZER + NEO-7M GPS
//  + Bluetooth LE telemetry
//  ML: TFLite INT8 FallDetector (4-class, 150-sample window, 100 Hz)
//      Classes: 0=Normal  1=Near-Fall  2=Pre-Fall  3=Actual Fall
// ================================================================

#include <Wire.h>
#include <HardwareSerial.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>
#include <esp_system.h>
#include <math.h>
#include <atomic>
#include <cstdint>
#include <esp_heap_caps.h>
#include <Adafruit_NeoPixel.h>

constexpr int STRIP_PIN = 5;
constexpr int STRIP_LED_COUNT = 8;
Adafruit_NeoPixel helmetStrip(STRIP_LED_COUNT, STRIP_PIN, NEO_GRB + NEO_KHZ800);

// model_data.h must expose:
//   g_model_data[]  g_model_data_len
//   FEATURE_MEAN[7]  FEATURE_STD[7]
//   INPUT_SCALE  INPUT_ZERO_POINT  OUTPUT_SCALE  OUTPUT_ZERO_POINT
//   WINDOW_SIZE(150)  NUM_FEATURES(7)  NUM_CLASSES(4)
//   FALL_CONFIRM_WINDOWS(3)  CONFIDENCE_THRESHOLD(0.80)
//   FALL_CLASS_IDX(3)  NEAR_FALL_CLASS_IDX(1)
#include "model_data.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"


// ======================= PINS =======================

#define MPU_ADDR      0x68

const int VIBRATION_PIN = 27;
const int LED_PIN       = 2;
const int BUZZER_PIN    = 4;


// ======================= BLUETOOTH LE =======================

const char* BLE_SERVICE_UUID = "f9c50001-2e16-4889-baf3-e7c0fd059a09";
const char* BLE_STATUS_UUID = "f9c50002-2e16-4889-baf3-e7c0fd059a09";
BLECharacteristic* helmetStatus = nullptr;
uint32_t alertId = 0;
bool monitoringResumed = false;
std::atomic<bool> muteRequested{false};
std::atomic<bool> appConnected{false};

class HelmetControlCallbacks : public BLECharacteristicCallbacks {
  void onWrite(BLECharacteristic* characteristic) override {
    if (characteristic->getValue() == "STOP_BUZZER") {
      muteRequested.store(true);
    }
  }
};

class HelmetBleCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer*) override {
    appConnected.store(true);
  }

  void onDisconnect(BLEServer*) override {
    appConnected.store(false);
    BLEDevice::startAdvertising();
  }
};

void setupBluetooth() {
  BLEDevice::init("HELMETSYNC");
  BLEServer* server = BLEDevice::createServer();
  static HelmetBleCallbacks callbacks;
  server->setCallbacks(&callbacks);
  BLEService* service = server->createService(BLE_SERVICE_UUID);
  helmetStatus = service->createCharacteristic(
    BLE_STATUS_UUID, BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY);
  helmetStatus->addDescriptor(new BLE2902());
  BLECharacteristic* control = service->createCharacteristic(
    "f9c50003-2e16-4889-baf3-e7c0fd059a09", BLECharacteristic::PROPERTY_WRITE);
  static HelmetControlCallbacks controlCallbacks;
  control->setCallbacks(&controlCallbacks);
  service->start();
  BLEAdvertising* advertising = BLEDevice::getAdvertising();
  advertising->addServiceUUID(BLE_SERVICE_UUID);
  advertising->setScanResponse(true);
  advertising->start();
  Serial.println("[BLE] HELMETSYNC ready");
}

// ======================= TUNING VALUES =======================

const float FREEFALL_G        = 0.40f;
const int   FREEFALL_SAMPLES  = 3;

const float IMPACT_G          = 2.5f;

const float TILT_LIMIT_DEG    = 45.0f;
const int   TILT_SAMPLES      = 5;

const unsigned long WINDOW_MS   = 1500UL;
const unsigned long ALERT_MS    = 5000UL;
const unsigned long COOLDOWN_MS = 3000UL;

const unsigned long SAMPLE_MS    = 10UL;   // 100 Hz main loop
const unsigned long DEBUG_MS     = 250UL;
const unsigned long BLE_STATUS_INTERVAL = 250UL;

const float LSB_PER_G   = 16384.0f;
const float LSB_PER_DPS = 131.0f;

const float FILTER_ALPHA = 0.25f;

unsigned long lastGpsByteTime    = 0;
unsigned long lastGpsStatusPrint = 0;


// ================================================================
//  ML MODEL  (INT8 quantised, 100 Hz, window=150, features=7)
// ================================================================

// ----- sampling -----
const unsigned long ML_SAMPLE_MS = 10UL;   // 100 Hz matches training

// ----- tensor arena -----
// 56 KB is comfortable for a small 1-D CNN on ESP32.
// Increase to 72 KB if AllocateTensors() fails.
const int TENSOR_ARENA_SIZE = 56 * 1024;

uint8_t* tensor_arena_raw = nullptr;
uint8_t* tensor_arena     = nullptr;

// ----- TFLite handles -----
const tflite::Model*       mlModel       = nullptr;
tflite::MicroInterpreter*  mlInterpreter = nullptr;
TfLiteTensor*              mlInput       = nullptr;
TfLiteTensor*              mlOutput      = nullptr;

// The INT8 Conv1D model uses: ExpandDims, Conv2D (mapped from Conv1D),
// MaxPool2D, ReduceMean (GlobalAveragePooling1D), FullyConnected, Softmax.
// Reshape + Shape + StridedSlice + Pack are needed for some TFLite
// Conv1D → Conv2D reshape bookkeeping.
tflite::MicroMutableOpResolver<10> mlResolver;

// ----- sliding window buffer -----
// Stores raw (un-normalised) sensor data; normalisation + quantisation
// happens just before inference.
float mlBuffer[WINDOW_SIZE][NUM_FEATURES];   // [150][7]
int   mlCount    = 0;
unsigned long mlLastSample = 0;

// ----- output / state -----
const char* mlActivity     = "WAITING";
float       mlConfidence   = 0.0f;
bool        mlReady           = false;
bool        mlPredictionReady = false;
bool        mlFallDetected    = false;
unsigned long mlLastPrediction = 0;

// Count consecutive fall predictions before triggering (reduces false positives
// from large-tilt / high-g non-fall events such as sharp braking).
int mlFallConsecutive = 0;


// ================================================================
//  ML SETUP
// ================================================================

bool setupML() {

  // ---- Allocate tensor arena from PSRAM/heap at runtime ----
  if (tensor_arena == nullptr) {
    tensor_arena_raw = (uint8_t*)heap_caps_malloc(
      TENSOR_ARENA_SIZE + 15, MALLOC_CAP_8BIT);
    if (tensor_arena_raw == nullptr) {
      Serial.println("[ML] ARENA ALLOCATION FAILED - not enough heap");
      return false;
    }
    uintptr_t aligned = ((uintptr_t)tensor_arena_raw + 15U) & ~(uintptr_t)15U;
    tensor_arena = (uint8_t*)aligned;
  }

  // ---- Register only the operators the model actually uses ----
  if (mlResolver.AddExpandDims()      != kTfLiteOk ||
      mlResolver.AddReshape()         != kTfLiteOk ||
      mlResolver.AddShape()           != kTfLiteOk ||
      mlResolver.AddStridedSlice()    != kTfLiteOk ||
      mlResolver.AddPack()            != kTfLiteOk ||
      mlResolver.AddConv2D()          != kTfLiteOk ||
      mlResolver.AddMaxPool2D()       != kTfLiteOk ||
      mlResolver.AddMean()            != kTfLiteOk ||   // GlobalAveragePooling1D
      mlResolver.AddFullyConnected()  != kTfLiteOk ||
      mlResolver.AddSoftmax()         != kTfLiteOk) {
    Serial.println("[ML] Operator registration failed");
    return false;
  }

  // ---- Load model ----
  mlModel = tflite::GetModel(g_model_data);
  if (mlModel->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("[ML] Schema mismatch: got %d expected %d\n",
                  (int)mlModel->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }

  // ---- Create interpreter ----
  static tflite::MicroInterpreter staticInterpreter(
    mlModel, mlResolver, tensor_arena, TENSOR_ARENA_SIZE);
  mlInterpreter = &staticInterpreter;

  if (mlInterpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("[ML] AllocateTensors() failed - increase TENSOR_ARENA_SIZE");
    return false;
  }

  mlInput  = mlInterpreter->input(0);
  mlOutput = mlInterpreter->output(0);

  // ---- Validate tensor shapes ----
  // Input:  [1, 150, 7, 1] or [1, 150, 7]  → INT8  → 1050 bytes
  // Output: [1, 4]                          → INT8  → 4 bytes
  if (mlInput  == nullptr ||
      mlOutput == nullptr) {
    Serial.println("[ML] Null tensor pointer");
    return false;
  }
  if (mlInput->type != kTfLiteInt8 || mlOutput->type != kTfLiteInt8) {
    Serial.printf("[ML] Unexpected tensor types: in=%d out=%d\n",
                  mlInput->type, mlOutput->type);
    return false;
  }
  // Expected bytes: 150 × 7 × 1 = 1050 (input), 4 (output)
  const int EXPECTED_INPUT_BYTES  = WINDOW_SIZE * NUM_FEATURES * 1;
  const int EXPECTED_OUTPUT_BYTES = NUM_CLASSES * 1;
  if ((int)mlInput->bytes  != EXPECTED_INPUT_BYTES  ||
      (int)mlOutput->bytes != EXPECTED_OUTPUT_BYTES) {
    Serial.printf("[ML] Tensor size mismatch: in=%d (expected %d), out=%d (expected %d)\n",
                  (int)mlInput->bytes,  EXPECTED_INPUT_BYTES,
                  (int)mlOutput->bytes, EXPECTED_OUTPUT_BYTES);
    return false;
  }

  Serial.println("[ML] Model ready  (INT8, 150-sample window, 7 features, 4 classes)");
  return true;
}


// ================================================================
//  ML BUFFER UPDATE + INFERENCE
// ================================================================

void updateML(float ax_ms2, float ay_ms2, float az_ms2,
              float gx_dps, float gy_dps, float gz_dps) {

  unsigned long now = millis();
  if (now - mlLastSample < ML_SAMPLE_MS) return;
  mlLastSample = now;

  // ---- 7th feature: acceleration magnitude ----
  float accel_mag = sqrtf(ax_ms2 * ax_ms2 +
                          ay_ms2 * ay_ms2 +
                          az_ms2 * az_ms2);

  // ---- Store raw sample (units match training: m/s² and °/s) ----
  mlBuffer[mlCount][0] = ax_ms2;
  mlBuffer[mlCount][1] = ay_ms2;
  mlBuffer[mlCount][2] = az_ms2;
  mlBuffer[mlCount][3] = gx_dps;
  mlBuffer[mlCount][4] = gy_dps;
  mlBuffer[mlCount][5] = gz_dps;
  mlBuffer[mlCount][6] = accel_mag;

  mlCount++;

  if (mlCount < WINDOW_SIZE) return;   // window not full yet

  // ================================================================
  //  Window full → normalise → quantise to INT8 → invoke
  // ================================================================
  for (int i = 0; i < WINDOW_SIZE; i++) {
    for (int j = 0; j < NUM_FEATURES; j++) {

      // Step 1: z-score normalisation (must match training StandardScaler)
      float normalised = (mlBuffer[i][j] - FEATURE_MEAN[j]) / FEATURE_STD[j];

      // Step 2: quantise to INT8
      //   q = round(normalised / INPUT_SCALE + INPUT_ZERO_POINT)
      //   clamped to [-128, 127]
      float q_f = roundf(normalised / INPUT_SCALE + (float)INPUT_ZERO_POINT);
      if (q_f >  127.0f) q_f =  127.0f;
      if (q_f < -128.0f) q_f = -128.0f;

      // Index into flat [150 × 7] buffer
      mlInput->data.int8[i * NUM_FEATURES + j] = (int8_t)q_f;
    }
  }

  // ---- Run inference ----
  if (mlInterpreter->Invoke() != kTfLiteOk) {
    Serial.println("[ML] Invoke() failed");
    mlPredictionReady = false;
    mlFallDetected = false;
    mlFallConsecutive = 0;

    // Slide window forward by one step (keep last WINDOW_SIZE-1 samples)
    for (int i = 0; i < WINDOW_SIZE - 1; i++)
      for (int j = 0; j < NUM_FEATURES; j++)
        mlBuffer[i][j] = mlBuffer[i + 1][j];
    mlCount = WINDOW_SIZE - 1;
    return;
  }

  // ---- Dequantise output INT8 → probability ----
  //   prob[c] = (out_int8[c] - OUTPUT_ZERO_POINT) * OUTPUT_SCALE
  float prob[NUM_CLASSES];
  int   bestIndex = 0;
  for (int c = 0; c < NUM_CLASSES; c++) {
    prob[c] = ((float)mlOutput->data.int8[c] - (float)OUTPUT_ZERO_POINT)
              * OUTPUT_SCALE;
    if (prob[c] > prob[bestIndex]) bestIndex = c;
  }

  mlActivity     = CLASS_NAMES[bestIndex];
  mlConfidence   = prob[bestIndex] * 100.0f;
  mlPredictionReady  = true;
  mlLastPrediction   = millis();

  Serial.printf("[ML] %-11s  %.1f%%  (N:%.2f NF:%.2f PF:%.2f AF:%.2f)\n",
                mlActivity, mlConfidence,
                prob[0]*100, prob[1]*100, prob[2]*100, prob[3]*100);

  // ---- Consecutive-window fall logic ----
  // Classes 1 (Near-Fall), 2 (Pre-Fall), 3 (Actual Fall) all indicate
  // a fall event.  Require FALL_CONFIRM_WINDOWS consecutive fall predictions
  // before setting mlFallDetected, to avoid false alarms from momentary
  // tilts or high-g cornering that do not constitute a real fall.
  bool thisPredictionIsFall =
    (bestIndex == FALL_CLASS_IDX || bestIndex == NEAR_FALL_CLASS_IDX || bestIndex == 2) &&
    (prob[bestIndex] >= CONFIDENCE_THRESHOLD);

  if (thisPredictionIsFall) {
    mlFallConsecutive++;
  } else {
    mlFallConsecutive = 0;
  }

  mlFallDetected = (mlFallConsecutive >= FALL_CONFIRM_WINDOWS);

  // ---- Slide window (50 % overlap — step = WINDOW_SIZE/2 = 75) ----
  // Using a step of 1 gives maximum sensitivity but costs more CPU.
  // A step of WINDOW_SIZE/2 halves CPU while still catching events.
  // Keep at step=1 for maximum real-time responsiveness on a helmet.
  for (int i = 0; i < WINDOW_SIZE - 1; i++)
    for (int j = 0; j < NUM_FEATURES; j++)
      mlBuffer[i][j] = mlBuffer[i + 1][j];
  mlCount = WINDOW_SIZE - 1;
}


// ======================= BUZZER =======================

void buzzerSetup() {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcAttach(BUZZER_PIN, 2000, 8);
#else
  ledcSetup(0, 2000, 8);
  ledcAttachPin(BUZZER_PIN, 0);
#endif
}

void buzzerWrite(uint8_t duty) {
#if ESP_ARDUINO_VERSION_MAJOR >= 3
  ledcWrite(BUZZER_PIN, duty);
#else
  ledcWrite(0, duty);
#endif
}


// ======================= STATE =======================

enum State { MONITOR, WINDOW, ALERT };
State state = MONITOR;

enum class StripMode { White, Red, Alert };

void updateHelmetStrip() {
  const StripMode mode = state == ALERT ? StripMode::Alert :
    (appConnected.load() ? StripMode::Red : StripMode::White);
  static StripMode displayedMode = StripMode::Alert;
  if (displayedMode == mode) return;

  const uint32_t white = helmetStrip.Color(255, 255, 255);
  const uint32_t red = helmetStrip.Color(255, 0, 0);

  helmetStrip.fill(mode == StripMode::Red ? red : white);
  if (mode == StripMode::Alert) {
    for (int pixel = 0; pixel < STRIP_LED_COUNT; pixel += 2) {
      helmetStrip.setPixelColor(pixel, red);
    }
  }

  helmetStrip.show();
  displayedMode = mode;
}

unsigned long lastSample   = 0;
unsigned long lastDebug    = 0;
unsigned long lastBleStatus = 0;
unsigned long eventTime    = 0;
unsigned long alertStart   = 0;
unsigned long cooldownUntil = 0;

int  freeFallCount = 0;
int  tiltCount     = 0;
bool tiltReached   = false;
bool vibSeen       = false;

bool ledStatus    = false;
bool buzzerStatus = false;


const char* eventType = "";


// ======================= MPU REFERENCE =======================

float refX = 0, refY = 0, refZ = 1;
float fX   = 0, fY   = 0, fZ   = 1;


// ======================= VIBRATION =======================

volatile unsigned long lastVibTime = 0;

void IRAM_ATTR vibrationISR() {
  lastVibTime = millis();
}


// ======================== GPS ========================

HardwareSerial GPS(2);
String gpsLine = "";
bool   gpsFix  = false;
int    gpsSats = 0;
double gpsLat  = 0;
double gpsLon  = 0;
unsigned long lastGpsGgaTime = 0;


// ======================= GPS HELPERS =======================

String getField(const String& s, int index) {
  int start = 0;
  for (int i = 0; i < index; i++) {
    start = s.indexOf(',', start);
    if (start < 0) return "";
    start++;
  }
  int end = s.indexOf(',', start);
  if (end < 0) end = s.length();
  return s.substring(start, end);
}

double nmeaToDecimal(const String& value, const String& hemi) {
  if (value.length() < 4) return 0;
  double v   = value.toDouble();
  int    deg = (int)(v / 100);
  double dec = deg + (v - deg * 100) / 60.0;
  if (hemi == "S" || hemi == "W") dec = -dec;
  return dec;
}

void parseGGA(const String& line) {
  String fix = getField(line, 6);
  gpsSats = getField(line, 7).toInt();
  lastGpsGgaTime = millis();
  const String latitude = getField(line, 2);
  const String northSouth = getField(line, 3);
  const String longitude = getField(line, 4);
  const String eastWest = getField(line, 5);
  gpsFix = fix.toInt() > 0 && latitude.length() >= 4 && longitude.length() >= 5 &&
           (northSouth == "N" || northSouth == "S") &&
           (eastWest == "E" || eastWest == "W");
  if (gpsFix) {
    gpsLat = nmeaToDecimal(latitude, northSouth);
    gpsLon = nmeaToDecimal(longitude, eastWest);
  }
}

void readGPS() {
  while (GPS.available()) {
    char c = GPS.read();
    lastGpsByteTime = millis();
    if (c == '\n') {
      if (gpsLine.startsWith("$GPGGA") || gpsLine.startsWith("$GNGGA"))
        parseGGA(gpsLine);
      gpsLine = "";
    } else if (c != '\r') {
      gpsLine += c;
      if (gpsLine.length() > 150) gpsLine = "";
    }
  }

  const unsigned long now = millis();
  const bool receiving = lastGpsByteTime != 0 && now - lastGpsByteTime <= 3000UL;
  if (!receiving || now - lastGpsGgaTime > 3000UL) {
    gpsFix = false;
    gpsSats = 0;
  }

  if (state == ALERT || now - lastGpsStatusPrint < 2000UL) return;
  lastGpsStatusPrint = now;
  if (gpsFix) {
    Serial.printf("[GPS] FIXED | Sats: %d | Lat: %.6f | Lon: %.6f\n",
                  gpsSats, gpsLat, gpsLon);
  } else if (receiving) {
    Serial.printf("[GPS] NO FIX | Receiving data | Sats: %d\n", gpsSats);
  } else {
    Serial.println("[GPS] NO FIX | No data received");
  }
}


// ======================= MPU6050 =======================

bool readMPU(float &ax, float &ay, float &az,
             float &gx, float &gy, float &gz) {
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x3B);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint16_t)MPU_ADDR, (size_t)14, true) != 14) return false;

  int16_t rax = (Wire.read() << 8) | Wire.read();
  int16_t ray = (Wire.read() << 8) | Wire.read();
  int16_t raz = (Wire.read() << 8) | Wire.read();
  Wire.read(); Wire.read();   // skip temperature
  int16_t rgx = (Wire.read() << 8) | Wire.read();
  int16_t rgy = (Wire.read() << 8) | Wire.read();
  int16_t rgz = (Wire.read() << 8) | Wire.read();

  ax = rax / LSB_PER_G;
  ay = ray / LSB_PER_G;
  az = raz / LSB_PER_G;
  gx = rgx / LSB_PER_DPS;
  gy = rgy / LSB_PER_DPS;
  gz = rgz / LSB_PER_DPS;
  return true;
}


// ======================= TILT =======================

float tiltFromReference(float x, float y, float z) {
  float dot = x*refX + y*refY + z*refZ;
  float m1  = sqrtf(x*x + y*y + z*z);
  float m2  = sqrtf(refX*refX + refY*refY + refZ*refZ);
  if (m1 < 0.01f || m2 < 0.01f) return 0;
  float c = dot / (m1 * m2);
  if (c >  1.0f) c =  1.0f;
  if (c < -1.0f) c = -1.0f;
  return acosf(c) * 180.0f / PI;
}


// ======================= CALIBRATION =======================

void calibrateReference() {
  Serial.println("Calibrating - keep helmet still in normal position...");
  float sx = 0, sy = 0, sz = 0;
  int   n  = 0;
  for (int i = 0; i < 150; i++) {
    float ax, ay, az, gx, gy, gz;
    if (readMPU(ax, ay, az, gx, gy, gz)) { sx += ax; sy += ay; sz += az; n++; }
    delay(10);
  }
  if (n > 0) { refX = sx/n; refY = sy/n; refZ = sz/n; }
  fX = refX; fY = refY; fZ = refZ;
  Serial.printf("Reference set: X=%.2f Y=%.2f Z=%.2f (g)\n", refX, refY, refZ);
}


// ======================= DASHBOARD =======================

void putLittleEndian32(uint8_t* target, uint32_t value) {
  for (int byte = 0; byte < 4; ++byte) {
    target[byte] = static_cast<uint8_t>(value >> (8 * byte));
  }
}

void sendHelmetStatus() {
  if (!helmetStatus) return;
  const bool validFix = gpsFix && isfinite(gpsLat) && isfinite(gpsLon) &&
                        gpsLat >= -90.0 && gpsLat <= 90.0 &&
                        gpsLon >= -180.0 && gpsLon <= 180.0;
  uint8_t packet[16] = {};
  packet[0] = 1; // Protocol version
  packet[1] = state == ALERT ? 2 : state == WINDOW ? 1 : 0;
  packet[2] = (validFix ? 1 : 0) | (monitoringResumed ? 2 : 0);
  packet[3] = static_cast<uint8_t>(gpsSats);
  putLittleEndian32(packet + 4, state == ALERT ? alertId : 0);
  if (validFix) {
    putLittleEndian32(packet + 8, static_cast<uint32_t>(lround(gpsLat * 1000000.0)));
    putLittleEndian32(packet + 12, static_cast<uint32_t>(lround(gpsLon * 1000000.0)));
  }
  helmetStatus->setValue(packet, sizeof(packet));
  helmetStatus->notify();
}

// ======================= ALERT =======================

void startAlert() {
  state      = ALERT;
  monitoringResumed = false;
  alertId = esp_random();
  if (alertId == 0) alertId = 1;
  alertStart = millis();

  Serial.println();
  Serial.println("================================");
  Serial.println("!!!   ACCIDENT DETECTED   !!!");
  Serial.println("================================");

  if (gpsFix) {
    Serial.printf("Location : %.6f, %.6f\n", gpsLat, gpsLon);
    Serial.printf("Map      : https://maps.google.com/?q=%.6f,%.6f\n", gpsLat, gpsLon);
    Serial.printf("Satellites: %d\n", gpsSats);
  } else {
    Serial.println("Location : no GPS fix");
  }
  Serial.println("LED + BUZZER ACTIVATED");
  Serial.println("Tap Stop Buzzer in the app to resume monitoring.");
  Serial.println("================================");

  digitalWrite(LED_PIN, HIGH);
  ledStatus    = true;
  buzzerWrite(128);
  buzzerStatus = true;
}

void updateAlert(unsigned long now) {
  const bool requested = muteRequested.exchange(false);
  if (state != ALERT) return;

  if (requested) {
    buzzerWrite(0);
    digitalWrite(LED_PIN, LOW);
    buzzerStatus = false;
    ledStatus = false;
    freeFallCount = 0;
    tiltCount = 0;
    tiltReached = false;
    vibSeen = false;
    fX = refX;
    fY = refY;
    fZ = refZ;
    mlCount = 0;
    mlPredictionReady = false;
    mlFallDetected = false;
    mlFallConsecutive = 0;
    mlActivity = "WAITING";
    mlConfidence = 0.0f;
    cooldownUntil = now + COOLDOWN_MS;
    state = MONITOR;
    monitoringResumed = true;
    Serial.println("[BLE] Buzzer stopped. Monitoring resumed.");
    sendHelmetStatus();
    return;
  }

  if (now - alertStart >= ALERT_MS && ledStatus) {
    digitalWrite(LED_PIN, LOW);
    ledStatus = false;
  }

  bool beepOn = ((now - alertStart) / 200) % 2 == 0;
  buzzerWrite(beepOn ? 128 : 0);
  buzzerStatus = beepOn;
}

// ======================== SETUP ========================

void setup() {
  Serial.begin(115200);

  helmetStrip.begin();
  helmetStrip.setBrightness(25);
  updateHelmetStrip();

  // Initialise ML before Bluetooth so the arena can claim heap first.
  mlReady = setupML();
  if (!mlReady)
    Serial.println("[ML] INITIALIZATION FAILED");
  else
    Serial.println("[ML] INITIALIZATION SUCCESSFUL");

  // ---- Outputs ----
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);
  buzzerSetup();
  buzzerWrite(0);

  // ---- Vibration sensor ----
  pinMode(VIBRATION_PIN, INPUT);
  attachInterrupt(digitalPinToInterrupt(VIBRATION_PIN), vibrationISR, CHANGE);

  // ---- MPU6050 ----
  Wire.begin(21, 22);
  Wire.beginTransmission(MPU_ADDR);
  Wire.write(0x6B); Wire.write(0);
  Wire.endTransmission();
  delay(100);

  // ---- GPS ----
  GPS.begin(9600, SERIAL_8N1, 16, 17);

  // ---- Banner ----
  Serial.println();
  Serial.println("================================");
  Serial.println(" SMART HELMET SYSTEM  v2.0");
  Serial.println(" MPU6050 + SW-420 + GPS + TFLite INT8");
  Serial.println("================================");

  calibrateReference();
  setupBluetooth();
  sendHelmetStatus();
  Serial.println("SYSTEM READY");
}


// ======================== LOOP ========================

void loop() {
  unsigned long now = millis();

  // ---- GPS ----
  readGPS();

  // ---- Alert update (always runs) ----
  updateAlert(now);
  updateHelmetStrip();

  if (state == ALERT) {
    if (now - lastBleStatus >= BLE_STATUS_INTERVAL) {
      lastBleStatus = now;
      sendHelmetStatus();
    }
    return;
  }

  // ---- Sensor timing (100 Hz) ----
  if (now - lastSample < SAMPLE_MS) return;
  lastSample = now;

  // ---- Read MPU6050 ----
  float ax, ay, az, gx, gy, gz;
  if (!readMPU(ax, ay, az, gx, gy, gz)) return;

  // ==============================================================
  //  Feed ML model
  //  Training units: accel in m/s²,  gyro in °/s
  //  MPU raw gives accel in g → multiply by 9.80665 to get m/s²
  //  MPU raw gives gyro in °/s already (after dividing by LSB_PER_DPS)
  // ==============================================================
  if (mlReady) {
  // Trial correction for the rear-mounted MPU6050.
  const float c = 0.208f;  // cos(78 degrees)
  const float s = 0.978f;  // sin(78 degrees)

  const float modelAy = c * ay - s * az;
  const float modelAz = s * ay + c * az;
  const float modelGy = c * gy - s * gz;
  const float modelGz = s * gy + c * gz;

  updateML(ax * 9.80665f, modelAy * 9.80665f, modelAz * 9.80665f,
           gx, modelGy, modelGz);
}

  // Inference may publish a prediction after this loop iteration began.
  now = millis();

  // ---- Derived values ----
  float accG     = sqrtf(ax*ax + ay*ay + az*az);
  float gyroDps  = sqrtf(gx*gx + gy*gy + gz*gz);

  // ---- Low-pass filter for tilt ----
  fX += FILTER_ALPHA * (ax - fX);
  fY += FILTER_ALPHA * (ay - fY);
  fZ += FILTER_ALPHA * (az - fZ);
  float tilt = tiltFromReference(fX, fY, fZ);

  // ---- Vibration ----
  bool vibNow = (lastVibTime != 0) && ((now - lastVibTime) < 300);

  if (now - lastBleStatus >= BLE_STATUS_INTERVAL) {
    lastBleStatus = now;
    sendHelmetStatus();
  }

  // ---- Debug print ----
  if (now - lastDebug >= DEBUG_MS) {
    lastDebug = now;
    Serial.printf("ACC:%.2fg TILT:%.1f° GYRO:%.0f°/s VIB:%d [%s] ML:%s(%.1f%%) consec:%d\n",
                  accG, tilt, gyroDps, vibNow ? 1 : 0,
                  state == MONITOR ? "MONITOR" : "WINDOW",
                  mlActivity, mlConfidence, mlFallConsecutive);
  }


  // ==============================================================
  //  MONITOR STATE
  // ==============================================================
  if (state == MONITOR) {
    if (accG < FREEFALL_G) freeFallCount++;
    else                   freeFallCount = 0;

    bool freeFall = (freeFallCount >= FREEFALL_SAMPLES);
    bool impact   = (accG > IMPACT_G);

    // Remember a brief trigger while ML, tilt and vibration catch up.
    if (mlReady && (freeFall || impact) &&
        (long)(now - cooldownUntil) >= 0) {

      state     = WINDOW;
      eventTime = now;
      tiltCount = 0;
      tiltReached = false;
      vibSeen     = false;
      freeFallCount = 0;
      eventType = freeFall ? "FREE-FALL" : "STRONG IMPACT";

      Serial.printf(">> EVENT: %s (%.2fg) - confirmation window started\n",
                    eventType, accG);
    }
    return;
  }


  // ==============================================================
  //  WINDOW STATE  — need tilt ≥ 45° AND vibration AND ML still confirms
  // ==============================================================
  if (state == WINDOW) {
    // ---- Window expired ----
    if (now - eventTime > WINDOW_MS) {
      Serial.printf("Window expired - no accident  (tilt:%s  vib:%s  mlFall:%s)\n",
                    tiltReached ? "YES" : "NO",
                    vibSeen     ? "YES" : "NO",
                    mlFallDetected ? "YES" : "NO");
      state = MONITOR;
      return;
    }

    // ---- Tilt check ----
    if (tilt >= TILT_LIMIT_DEG) tiltCount++;
    else                        tiltCount = 0;
    if (tiltCount >= TILT_SAMPLES) tiltReached = true;

    // ---- Vibration check ----
    unsigned long vt = lastVibTime;
    if (vt != 0 && (long)(vt - (eventTime - 100)) >= 0)
      vibSeen = true;

    // ---- Accident confirmed ----
    if (tiltReached && vibSeen &&
        mlPredictionReady &&
        mlFallDetected &&
        (now - mlLastPrediction <= 3000UL)) {

      Serial.printf("Confirmed: tilt=%.1f° vib=YES event=%s ML=%s(%.1f%%)\n",
                    tilt, eventType, mlActivity, mlConfidence);
      startAlert();
      return;
    }
  }
}
