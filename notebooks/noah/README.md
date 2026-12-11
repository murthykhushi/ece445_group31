# Noah's Lab Notebook

## 12/1

### Objectives:
- Deliver the ECE 445 mock presentation and collect actionable feedback for the final presentation.

### What was done:
Completed the mock presentation and recorded the following revision items for the final slide deck and delivery:

- Timing: Practice pacing to stay cleanly within the allotted time limit.
- Technical Emphasis: Shift to a heavier hardware focus and expand hardware coverage across multiple slides rather than compressing it.
- Audience Alignment: Tailor depth and terminology for the professor.
- Slide Design: Reduce on-slide text density; move detailed talking points to separate speaker notes during delivery.

## 11/29-11/30

### Objectives:
- Integrate soldered PCB hardware with firmware and run pre-demo system tests.
- Prepare hardware and software for the mock presentation.

### What was done:
Me and Michael came back to school on Sunday to try to fix the USB-C connection (crystal oscillator issue). We had the new components and reflowed the capacitors onto the board. We were able to connect the USB-C and it was detected from our local device. While Michael left to grab the squishmallow enclosure for the project, I was doing more testing when I lost connection with the device. I later figured this issue could be resolved by plugging into specific ports (not entirely sure why since the two I tested between had the same capabilities). The rest of these two days were spent working on firmware.

Some issues ran into during firmware development included petting state management and drawing the face. Because time or resources redrawing the entire screen every time it blinked or transitioned into a new state, we settled for delta rendering, meaning that we redrew sections of the screen pixel-by-pixel. The petting mechanism is still broken as it is ticking every time it increases the score. Will work on this later, but for demonstration purposes it meets all of our high level requirements.

UPDATE:
I fixed the servo ticking by removing state updates during petting. Redrawing the screen created stall time and paused the servo motion in between updates. Everything works smoothly now and this is likely our final project completed.

## 11/16-11/19

### Objectives:
- Solder components onto the custom Focus Desk-Companion PCB (11/16).
- Perform initial board bring-up, power-rail verification, and subsystem testing (11/17–11/18).

### What was done:
Although we were waiting on our additional round PCBs to arrive at ECEB, we decided to try soldering the version on hand to see what works. This round we had the stencil so Khushi and I spent the evening soldering the components we had available using thermal paste and baking in the PCB oven. I finished by hand soldering the external pins.

The next day, we tried the power-on sequence. We started by measuring the rails powered by the external 5 V power. After fixing the orientation of one of our diodes and an IC with the reflow machine, the readings for those rails were correct, being 5 V and 3.3 V. So our power subsystem looked ok. Next, we attempted connecting to the microcontroller using the ST-link, and it was able to be flashed and detected with the power on. We ran into an error while trying to get the LED working as well as the USB-C connection, and decided to come back the next day to complete component testing.

We then tested each of the components: ultrasonic sensor, LCD screen, button, and servo motor. With each of these working, we focused on finding a solution to the USB-C connection. Our TA Tim gave us hints during the meeting in the morning and we ordered new 15 pF capacitors to try instead of the 10 pF capacitors we were using. Later, I figured that it is because the load capacitance for the crystal oscillator was 10 pF. The two 10 pF we used did not provide enough capacitance. 15 pF with stray capacitance from the board should be enough to get it working. With these tests working, we decided to mount the pieces into the physical enclosement for the mock demo, showing basic functionality without data streaming.

## 11/9

### Objectives:
- Update firmware to display facial expressions instead of plain text
- Restore focus states from proposal/design documents in code (including hysterisis)
- Update data payload to match proposal/design documents
- Added increased petting (ultrasonic sensor) functionality

### What was done:
I focused on integrating the machine-learning pipeline with the microcontroller firmware. I made key changes to the software, creating a new file called `live_inference_test.py`. In it, I focused on reusing the core proposal architecture, which includes the aggregate scoring and smoothing. I also updated the host script to transmit framed ASCII packets over USB serial every 2000 ms matching the proposal format: `$GF,<state_id>,<score>*<XOR_checksum>\n`

I also worked on the firmware by updating a PlatformIO project's `main.cpp` to update the display without full screen redraws. To satisfy this, I implemented off-screen RAM buffers (`TFT_eSprite`). Delta updates push only modified bounding boxes (eyes, mouth/cheeks, HUD text) in ~18 ms.

The petting system also got implemented using the previously integrated HC-SR04 ultrasonic sensor. I added a bi-directional petting protocol where when petted, the device locks the happy `^ ^` eyes open (suspending blinking), flashes the LED status indicator on GPIO 25, and streams an upstream telemetry event (`EVENT:PET_BOOST:<pts>`) over USB serial to `live_inference_test.py`. The host script then reads the petting boost non-blockingly, increases smoothed_score accordingly, and transmits an updated state packet back down to the board.

To test the servo motor functionality, I utilized the small LED setup on GPIO 25. My configuration consisted of a Windows device connected over USB-C COM3 port at 115200 baud.

UPDATE

Before leaving the lab session, Michael was able to bring over the servo we were planning to use. After identifying that we needed separate 5V and 3.3V rails, I identified the LM3940 1-A Low-Dropout Regulator (available in self-service) for our purposes, and added wiring and capacitors to implement the physical servo.

## 11/5

### Objectives:
- Outline and draft the Individual Progress Report (IPR).
- Document verified hardware specifications and contingency plans.

### What was done:
Drafted the introduction, design, and testing sections of the IPR. Formalized the core hardware and interface specifications for the system:
- USB-C Power/Data: 5.1 kΩ CC termination resistors.
- Power Regulation: `AMS1117-3.3` voltage regulator rail for 3.3V logic.
- Display Interface: SPI bus operating at >= 18MHz.Actuation: 50 Hz PWM control signal for the HS-311 servo.
- Host Pipeline & Contingency: Documented MediaPipe face-detection integration and defined fallback/contingency plans between the ESP32 prototype and final STM32F103C8T6 PCB.

## 11/3

### Objectives:
- Bring up the ESP32 development board (`2a4rq-esp32`) on Windows 11 using PlatformIO as a functional stand-in for the STM32 PCB.
- Integrate the ILI9488 SPI TFT display and RCWL-1601 ultrasonic sensor.

### What was done:
Upload & Power Debugging: Resolved PlatformIO upload failures and 3.3V power instability on Windows 11 by powering the breadboard setup from an external DC bench power supply.

Display Integration: Wired the `ILI9488 TFT SPI` display (non-touch configuration), corrected pin mappings, and flipped the screen orientation 180° to match the enclosure layout.

Sensor & Timer Logic: Added an LED indicator and RCWL-1601 ultrasonic sensor on unused GPIO pins to support snooze functionality. Adjusted timer logic and configured the host polling interval (POLL_INTERVAL_SEC) to 5 seconds for stable testing.

## 10/29

### Objectives:
- Finalize the Focus Desk-Companion PCB layout in KiCad 10.0.7 and resolve all Design Rule Check (DRC) errors before fabrication.

### What was done:
Design Revisions: Removed the vibration subsystem from the schematic/layout and finalized mixed 3.3V/5V logic routing alongside dedicated HS-311 servo power.

DRC & Routing Fixes: Resolved annular width DRC violations (actual 0.1000 mm vs. minimum 0.1500 mm constraint) and subsequent layout clearances.

Power & Ground Layout: Configured ground plane fills, verified signal step-down routing for J8, and set power trace widths (EXT_5V / FUSED_5V at 1.0 mm; 3.3V power traces evaluated at 0.5 mm vs. 0.25 mm). Routed 5V power for the display and ultrasonic sensor across top (red) and bottom (blue) copper layers.

## 10/20

### Objectives:
- Meet as a team to discuss work distribution and POA for the next week
- Complete any work as discussed during the team meeting

### What was done:
We met as a team to talk about what work we needed to do over the next week. Michael would help out with any software as needed like finetuning but focus on making updates to the PCB, Khushi would continue working in the repository she started, and I would add Windows device compatibility and test locally. 

As I began testing, I noticed a few things were off, such as the OS compatibility issue. I solved that by checking the `sys` format and downloading the respective package and using it based on the check. The next issue I found was an `AttributeError: module 'mediapipe' has no attribute 'solutions'`. I discovered that the code was using an outdated package via the Google AI Edge API. By reading through documentation at the [Google API Docs](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/python), I was able to update the existing code and successfully ran the program locally.

## 10/12

### Objectives:
- Build a working Servo demo using an ESP32 as a placeholder

### What was done:
By making use of the borrowed ESP32 development board, tactile button, and servo motor, we put together a small working demo using a Python Script and Arduino project. The biggest issue we ran into was connecting the personal device (laptop) to the ESP32. After a short while, we found out that we needed to use a Mac device as opposed to Windows due to a small port error. By making the switch, running a local Python script, and loading the code to the ESP32, we were able to get a small demo of facial detection stopping the servo, a lack of presence to start it, and the button to snooze the servo motor.

## 10/11

### Objectives:
- Create plan of action for upcoming breadboard demo
- Pick up what we can from our order

### What was done:
On Thursday, Michael finalized the PCB parts and order with our TA Tim. Our order was then confirmed and the E-Shop parts were delivered to the lab.
In the lab:
- We organized our parts by what we can use on breadboard and what we couldn't (eg. sorting the capactiors, resistors, LED, and button)
- Found equivalent parts from our old ECE kits
- Built a button for demonstration. Only subsystem we can build with our current parts.

## 10/7

### Objectives:
- Conduct an in-depth technical review of the power system, display, and mechanical actuation subsystems ahead of the Design Review with the professor and TAs.

### What was done:
Analyzed technical trade-offs, component selection, hardware integration, pricing, and modular verification plans across the three primary hardware subsystems. Identified potential integration risks (shared 5V/3.3V power draw during servo spikes, SPI throughput for display updates) and prepared justification notes for the Design Review Q&A.

## 10/6

### Objectives:
- Determine which parts need to be ordered
- Delegate work to complete upcoming work for breadboard demo
- Delegate section parts for design review presentation

### What was done:
Michael shared an excel spreadsheet of the parts that can be ordered from the E-Shop. What still needs to be specially ordered is the display, servo, and sensors. He would also finish the remaining work on the PCB before running it through the PCBWay audit. Sections were selected for the presentation.

## 9/29

### Objectives:
- Complete work on PCB KiCad schematics and board design
- Configure STM32 microcontroller based on schematics
- Work on Design Document

### What was done:
Michael worked on designing the PCB schematic and board design. After we reviewed and were satisfied with the schematics that he provided, I began to work on completing the STM32 microcontroller project setup. This included setting up pins, configuring clocks and GPIOs, and ensuring that the generated code was accurate to our design.

The SYSCLK is derived from the 8MHz crystal oscillator. To achieve the 48MHz frequency required for USB operation, the 8MHz clock is routed through the PLL and multiplied by 6.

The servo requires a 50MHz (20ms period) PWM signal, which is derived from TIM2. TIM2 is derived from the 48MHz clock, so the prescalar, auto-reload register (ARR), and pulse needed to be configured. To achieve the 1 microsecond timer tick, the 48MHz clock is divided by 48 and since the prescalar is zero-indexed, the value is set to 47. Now with a 1 microsecond tick, generating a 20ms period requires 20,000 ticks, so ARR is set to 19,999 (again, zero-indexed). To center a servo at 90 degrees, a 1.5ms pulse is required, so pulse value is set at 1500.
