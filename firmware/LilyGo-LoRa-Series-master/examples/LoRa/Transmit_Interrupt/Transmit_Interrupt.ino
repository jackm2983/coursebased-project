#include "LoRaBoards.h"
#include <RadioLib.h>

#define MEASURE_PIN 4
#define CONFIG_RADIO_FREQ 915.0
#define CONFIG_RADIO_OUTPUT_POWER 22
#define CONFIG_RADIO_BW 125.0

SX1262 radio = new Module(
  RADIO_CS_PIN,
  RADIO_DIO1_PIN,
  RADIO_RST_PIN,
  RADIO_BUSY_PIN
);

static int transmissionState = RADIOLIB_ERR_NONE;
static volatile bool transmittedFlag = false;
static const char payload[] = "PWRTEST";

void setFlag(void) {
  digitalWrite(MEASURE_PIN, LOW);
  transmittedFlag = true;
}

void startPacket() {
  digitalWrite(MEASURE_PIN, HIGH);

  transmissionState = radio.startTransmit(payload);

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
  radio.setCodingRate(6);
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