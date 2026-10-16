#include "LoRaBoards.h"
#include <RadioLib.h>
#if defined(ESP32)
#include <esp_sleep.h>
#endif

#define MARK_PIN 4              // move to a gpio not used by LoRaBoards.h

// uplink: us915 dr0 (sf10, 125 khz), rotating over sub-band 1 channels 0-7
#define UPLINK_BASE_FREQ_MHZ 902.3
#define UPLINK_CHANNEL_STEP_MHZ 0.2
#define UPLINK_CHANNELS 8
#define UPLINK_SF 10
#define UPLINK_BW_KHZ 125.0

// downlink windows: rx1 at dr10 (sf10, 500 khz), rx2 at dr8 (sf12, 500 khz)
#define DOWNLINK_FREQ_MHZ 923.3
#define RX1_SF 10
#define RX2_SF 12
#define DOWNLINK_BW_KHZ 500.0

// lorawan class a timing, measured from the end of the uplink
#define RECEIVE_DELAY1_MS 1000
#define RECEIVE_DELAY2_MS 2000
#define RX_WINDOW_SYMBOLS 8

#define LORAWAN_SYNC_WORD 0x34  // public lorawan network
#define LORAWAN_PREAMBLE 8
#define LORAWAN_CR 5            // 4/5

#define CYCLE_INTERVAL_MS 3000
#define USE_MCU_SLEEP 1         // 1: esp32 light sleep between uplinks, 0: delay()

// one cycle per power, highest to lowest
const int TX_POWERS_DBM[] = {22, 20, 17, 14, 11, 8, 5, 2};
const size_t POWER_COUNT = sizeof(TX_POWERS_DBM) / sizeof(TX_POWERS_DBM[0]);

SX1262 radio = new Module(RADIO_CS_PIN, RADIO_DIO1_PIN, RADIO_RST_PIN, RADIO_BUSY_PIN);

// 13 bytes of lorawan mac overhead + 10 application bytes
static uint8_t payload[23] = {
  0x40, 0x01, 0x02, 0x03, 0x04, 0x00, 0x01, 0x00, 0x01,
  0x50, 0x57, 0x52, 0x54, 0x45, 0x53, 0x54, 0x31, 0x32, 0x33,
  0xAA, 0xBB, 0xCC, 0xDD
};

static volatile bool txDone = false;
static volatile uint32_t txDoneUs = 0;
static size_t cycle = 0;

#if defined(ESP32)
IRAM_ATTR
#endif
void onTxDone() {
  if (!txDone) {
    txDoneUs = micros();
    txDone = true;
  }
}

// each call toggles the pin, so every edge on the scope is a state boundary
inline void mark() {
  digitalWrite(MARK_PIN, !digitalRead(MARK_PIN));
}

void halt(const char *what, int state) {
  Serial.printf("%s failed, code %d\n", what, state);
  while (true) delay(1000);
}

int configure(float freqMhz, uint8_t sf, float bwKhz, bool downlink) {
  int state = radio.setFrequency(freqMhz);
  if (state == RADIOLIB_ERR_NONE) state = radio.setSpreadingFactor(sf);
  if (state == RADIOLIB_ERR_NONE) state = radio.setBandwidth(bwKhz);
  if (state == RADIOLIB_ERR_NONE) state = radio.setCodingRate(LORAWAN_CR);
  if (state == RADIOLIB_ERR_NONE) state = radio.setSyncWord(LORAWAN_SYNC_WORD);
  if (state == RADIOLIB_ERR_NONE) state = radio.setPreambleLength(LORAWAN_PREAMBLE);
  if (state == RADIOLIB_ERR_NONE) state = radio.setCRC(!downlink);  // downlinks carry no crc
  if (state == RADIOLIB_ERR_NONE) state = radio.invertIQ(downlink);  // downlinks use inverted iq
  return state;
}

uint32_t windowMs(uint8_t sf) {
  float symbolMs = (float)(1UL << sf) / DOWNLINK_BW_KHZ;
  return (uint32_t)ceilf(RX_WINDOW_SYMBOLS * symbolMs);
}

void waitSinceTxDone(uint32_t delayMs) {
  while (micros() - txDoneUs < delayMs * 1000UL) {}
}

void rxWindow(uint8_t sf) {
  int state = radio.standby();  // wakes the radio from sleep
  if (state == RADIOLIB_ERR_NONE) state = configure(DOWNLINK_FREQ_MHZ, sf, DOWNLINK_BW_KHZ, true);
  if (state == RADIOLIB_ERR_NONE) state = radio.startReceive();
  if (state != RADIOLIB_ERR_NONE) halt("rx window", state);
  delay(windowMs(sf));
  radio.standby();
}

void setup() {
  Serial.begin(115200);
  pinMode(MARK_PIN, OUTPUT);
  digitalWrite(MARK_PIN, LOW);
  setupBoards();
  delay(1500);

  int state = radio.begin();
  if (state != RADIOLIB_ERR_NONE) halt("begin", state);
  radio.setPacketSentAction(onTxDone);

  state = configure(UPLINK_BASE_FREQ_MHZ, UPLINK_SF, UPLINK_BW_KHZ, false);
  if (state != RADIOLIB_ERR_NONE) halt("uplink config", state);

  Serial.printf("uplink sf%d/%.0f khz, %u bytes, airtime %lu us\n", UPLINK_SF, UPLINK_BW_KHZ,
                (unsigned)sizeof(payload), (unsigned long)radio.getTimeOnAir(sizeof(payload)));
  Serial.printf("rx1 window %lu ms, rx2 window %lu ms\n",
                (unsigned long)windowMs(RX1_SF), (unsigned long)windowMs(RX2_SF));
  Serial.println("powers: 22, 20, 17, 14, 11, 8, 5, 2 dbm, one cycle each");
  Serial.flush();
}

void loop() {
  if (cycle >= POWER_COUNT) {
    radio.sleep();
    while (true) delay(1000);
  }
  int powerDbm = TX_POWERS_DBM[cycle];
  float uplinkFreq = UPLINK_BASE_FREQ_MHZ + UPLINK_CHANNEL_STEP_MHZ * (cycle % UPLINK_CHANNELS);

  mark();  // 1: wake up

  mark();  // 2: radio preparation
  int state = radio.standby();
  if (state == RADIOLIB_ERR_NONE) state = configure(uplinkFreq, UPLINK_SF, UPLINK_BW_KHZ, false);
  if (state == RADIOLIB_ERR_NONE) state = radio.setOutputPower(powerDbm);
  if (state == RADIOLIB_ERR_NONE) state = radio.setCurrentLimit(140);
  if (state != RADIOLIB_ERR_NONE) halt("uplink config", state);
  txDone = false;

  state = radio.startTransmit(payload, sizeof(payload));
  if (state != RADIOLIB_ERR_NONE) halt("transmit", state);
  mark();  // 3: transmission
  while (!txDone) {}

  mark();  // 4: wait for the 1st window
  radio.finishTransmit();
  radio.sleep();
  waitSinceTxDone(RECEIVE_DELAY1_MS);

  mark();  // 5: 1st receive window
  rxWindow(RX1_SF);

  mark();  // 6: wait for the 2nd window
  radio.sleep();
  waitSinceTxDone(RECEIVE_DELAY2_MS);

  mark();  // 7: 2nd receive window
  rxWindow(RX2_SF);

  mark();  // 8: radio off
  radio.sleep();

  mark();  // 9: post-processing
  cycle++;

  mark();  // 10: sleep until the next uplink
#if USE_MCU_SLEEP && defined(ESP32)
  esp_sleep_enable_timer_wakeup((uint64_t)CYCLE_INTERVAL_MS * 1000ULL);
  esp_light_sleep_start();
#else
  delay(CYCLE_INTERVAL_MS);
#endif
}

