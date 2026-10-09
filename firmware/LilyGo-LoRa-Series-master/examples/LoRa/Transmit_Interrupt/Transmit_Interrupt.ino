#include "LoRaBoards.h"
#include <RadioLib.h>

#define MEASURE_PIN 4
#define CONFIG_RADIO_FREQ 915.0
#define CONFIG_RADIO_OUTPUT_POWER 20
#define CONFIG_RADIO_BW 125.0

//const int spreadingFactors[] = {5, 7, 8, 9, 10, 11, 12};
//const int transmitPowers[] = {2, 5, 10, 14, 17, 20, 22};


SX1262 radio = new Module(
  RADIO_CS_PIN,
  RADIO_DIO1_PIN,
  RADIO_RST_PIN,
  RADIO_BUSY_PIN
);

static int transmissionState = RADIOLIB_ERR_NONE;
static volatile bool transmittedFlag = false;
static const char payload[] = "PWRTEST";
// static uint8_t payload[30] = {
//   0x50, 0x57, 0x52, 0x54, 0x45, 0x53, 0x54, 0x31,
//   0x32, 0x33, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
//   0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
//   0x49, 0x4A, 0x4B, 0x4C, 0x4D, 0x4E
// };

void setFlag(void) {
  digitalWrite(MEASURE_PIN, LOW);
  transmittedFlag = true;
}

void startPacket() {
  digitalWrite(MEASURE_PIN, HIGH);

  transmissionState = radio.startTransmit(payload);
  //transmissionState = radio.startTransmit(payload, sizeof(payload));

  if (transmissionState == RADIOLIB_ERR_NONE) {
    Serial.println("Transmit started: PWRTEST");
  } else {
    digitalWrite(MEASURE_PIN, LOW);
    Serial.print("Transmit start failed, code: ");
    Serial.println(transmissionState);
  }
}

void setup() {
  Serial.begin(115200);
  delay(500);

  pinMode(MEASURE_PIN, OUTPUT);
  digitalWrite(MEASURE_PIN, LOW);

  setupBoards();
  delay(1500);

  Serial.println();
  Serial.println("LoRa transmitter starting...");

  int state = radio.begin();

  if (state != RADIOLIB_ERR_NONE) {
    Serial.print("Radio initialization failed, code: ");
    Serial.println(state);

    while (true) {
      delay(1000);
    }
  }

  radio.setPacketSentAction(setFlag);
  radio.setFrequency(CONFIG_RADIO_FREQ);
  radio.setBandwidth(CONFIG_RADIO_BW);
  radio.setSpreadingFactor(5);
  radio.setCodingRate(5);
  radio.setSyncWord(0xAB);
  radio.setOutputPower(CONFIG_RADIO_OUTPUT_POWER);
  radio.setPreambleLength(16);
  radio.setCRC(true);

  Serial.println("Radio initialized");
  Serial.println("Frequency: 915.0 MHz");
  Serial.println("Bandwidth: 125.0 kHz");
  Serial.println("Spreading factor: 5");
  Serial.println("Sending every 5 seconds");

  startPacket();
}

void loop() {
  if (!transmittedFlag) {
    return;
  }

  transmittedFlag = false;

  Serial.println("Packet sent");
  delay(5000);

  startPacket();
}