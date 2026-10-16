#include "LoRaBoards.h"
#include <RadioLib.h>

#define MEASURE_PIN 4
#define CONFIG_RADIO_FREQ 915.0
#define CONFIG_RADIO_OUTPUT_POWER 22
#define CONFIG_RADIO_BW 250.0

SX1262 radio = new Module(
  RADIO_CS_PIN,
  RADIO_DIO1_PIN,
  RADIO_RST_PIN,
  RADIO_BUSY_PIN
);

static volatile bool receivedFlag = false;
static String payload;

void setFlag(void) {
  receivedFlag = true;
}

void startReceiver() {
  int state = radio.startReceive();

  if (state == RADIOLIB_ERR_NONE) {
    digitalWrite(MEASURE_PIN, HIGH);
    Serial.println("Listening...");
  } else {
    digitalWrite(MEASURE_PIN, LOW);
    Serial.print("Receive start failed, code: ");
    Serial.println(state);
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
  Serial.println("LoRa receiver starting...");

  int state = radio.begin();

  if (state != RADIOLIB_ERR_NONE) {
    Serial.print("Radio initialization failed, code: ");
    Serial.println(state);

    while (true) {
      delay(1000);
    }
  }

  radio.setPacketReceivedAction(setFlag);
  radio.setFrequency(CONFIG_RADIO_FREQ);
  radio.setBandwidth(CONFIG_RADIO_BW);
  radio.setSpreadingFactor(11);
  radio.setCodingRate(6);
  radio.setSyncWord(0xAB);
  radio.setOutputPower(CONFIG_RADIO_OUTPUT_POWER);
  radio.setPreambleLength(16);
  radio.setCRC(true);

  Serial.println("Radio initialized");
  Serial.println("Frequency: 915.0 MHz");
  Serial.println("Bandwidth: 125.0 kHz");
  Serial.println("Spreading factor: 5");

  startReceiver();
}

void loop() {
  if (!receivedFlag) {
    return;
  }

  receivedFlag = false;
  digitalWrite(MEASURE_PIN, LOW);

  int state = radio.readData(payload);

  if (state == RADIOLIB_ERR_NONE) {
    Serial.print("Received: ");
    Serial.println(payload);

    Serial.print("RSSI: ");
    Serial.print(radio.getRSSI());
    Serial.println(" dBm");

    Serial.print("SNR: ");
    Serial.print(radio.getSNR());
    Serial.println(" dB");
  } else {
    Serial.print("Read failed, code: ");
    Serial.println(state);
  }

  startReceiver();
}