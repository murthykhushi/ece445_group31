**9/18 - Machine Shop Conversation**

Met with Gregg at the machine shop to get advice on the physical housing and PCB layout:

Board Layout: Keep PCB footprint around 4" x 4" with standard 1/8" mounting holes. Put all I/O connectors on the same edge to keep wiring tidy.
Ports & Controls: Use remote/panel-mount buttons and a remote USB plug so we don't have to align board components directly against the enclosure walls.
Enclosure: Since the shop doesn't do 3D printing and machining an animal shape is impractical, use a stuffed animal plushie to hold the core electronics box.
Feedback & Lighting: Add a simple buzzer and vibration motor for quick haptic/audio alerts (like an alarm clock). Place LEDs along the bottom for an underglow look rather than bare front-facing LEDs.
Next Steps:

Update KiCad outline to 4" x 4" with 1/8" corner holes and single-edge I/O grouping.
Source panel-mount buttons, a remote USB extension, and a suitable plushie.


**10/16 - Design Review Feedback and Improvements**

During our design review, we received feedback that our project needed more technical complexity. Since our hardware design is relatively straightforward and we are all Computer Engineering students, we decided to focus on improving the software side of our project.

After discussing possible improvements, we proposed three changes to Professor Gruev:

Supervised Machine Learning: Replace our hardcoded weighted focus score with a trained Random Forest model. We plan to collect our own sensor data and self-reported focus labels to train and evaluate the model.

Concurrent C++ Architecture: Separate computer vision, OS telemetry, and USB communication into different threads to reduce delays and improve system responsiveness.

GPU-Accelerated Computer Vision: Use GPU processing for more advanced attention tracking, including head-pose estimation, eye tracking, and blink detection (PERCLOS), while maintaining CPU usage below 10%.

Professor's Feedback

Professor Gruev recommended prioritizing supervised ML and GPU-accelerated computer vision, since these would add the most meaningful technical complexity. He explained that simply using existing libraries would not be enough. We should demonstrate our own implementation decisions, optimization, and quantitative testing.

For ML, he suggested comparing our trained model against the original weighted scoring approach using proper training and validation methods. For GPU vision, we should measure accuracy, processing latency, and CPU utilization. He also noted that multithreading would be useful but is more of an architectural improvement unless we can demonstrate measurable performance gains.

He also reminded us that our custom PCB should serve an important function in the project and be properly integrated with our software.

Breadboard Demo Troubleshooting

During our breadboard demonstration, our circuit initially failed to operate as expected. We spent time troubleshooting the ESP32, servo motor, and control signals to identify the problem. Although we could not demonstrate the full functionality during the demo, we were able to diagnose the issue afterward.

Professor Gruev confirmed that we would receive 7.5 points of partial credit for our troubleshooting efforts.

Next Steps

Based on the feedback, we plan to focus on developing an ML-based focus scoring system and improving our computer vision pipeline. We will collect training data, evaluate our model against the original scoring equation, and benchmark CPU usage and processing latency.

Takeaway: adding features alone does not necessarily increase engineering complexity, we need to quantify improvements and ensure our hardware and software work together reliably as a baseline

**10/18 - Fixing the software package**

Set up Noah’s software on my Mac using a Python virtual environment and installed the missing dependencies. Fixed inconsistent file paths and a missing reset method that would crash live inference. Updated the setup instructions and tested the camera, eye tracking, active-app detection, keyboard tracking, and focus predictions over two cycles and recorded those as part of training data. Windows compatibility fixes were included but still need testing with noah. Pushed the changes to michael-dev.

**10/22 - Machine Shop Conversation**
Date: October 20, 2026

1. Enclosure and PCB

we discussed the enclosure we plan to use, which measures approximately 7.2 × 5 × 2.2 inches.

The machine shop said the enclosure should work as long as the PCB and other components fit inside.

They reminded me that these are external dimensions, so I need to account for approximately 1–2 mm of wall thickness.

showed them the PCB layout, and they said the mounting holes looked fine from a mechanical standpoint. However, they couldn't verify the electrical design.

We sent the enclosure product link to the machine shop to order

2. Screen Placement

We discussed whether the screen should be mounted on the removable lid or the main enclosure body.

recommended prioritizing accessibility, since we'll likely need to troubleshoot the PCB more often than the screen.

We discussed keeping the screen fixed so we can remove the lid and easily access the PCB without disturbing the display.

The screen can potentially be glued into place after the necessary opening is cut into the enclosure.

3. Ultrasonic Sensor and Servo

I explained that the ultrasonic sensor would be placed on top of the stuffed animal to detect when someone moves their hand over it, simulating petting.

The sensor will connect to the PCB through wires rather than being mounted directly onto the board.

I also explained that the servo will control a tail-wagging mechanism.

Since our previous servo stopped working, I need to order a replacement and test the mechanism.

4. Screen Shipping and Project Timeline

I mentioned that our screen was being shipped from overseas, with an estimated delivery time of around 10 days.

The technician warned that overseas delivery estimates can be unreliable, especially without confirmed tracking information.

I found a similar screen on Amazon that costs more but could arrive sooner. I plan to look into ordering it as a backup.

The machine shop also has a large backlog of research and senior design projects, so they may not be able to start immediately after our parts arrive.

The technician emphasized that if our screen arrives too late, there may not be enough time to finish fabrication before the demo.

5. Next Steps

Send the enclosure link to the machine shop for ordering.

Confirm the PCB fits inside the enclosure.

Order a replacement servo.

Look into purchasing the screen from Amazon.

Finalize the screen mounting position and tail-wagging mechanism.

Bring all physical components to the machine shop so we can begin fitting and fabricating the enclosure.



**10/27 - Machine Shop Parts Drop off / CUDA Backend Implementation, final PCB design**
Date: October 27, 2026

1. Enclosure and PCB

we discussed the enclosure we plan to use, which measures approximately 7.2 × 5 × 2.2 inches.

The machine shop said the enclosure should work as long as the PCB and other components fit inside.

They reminded me that these are external dimensions, so I need to account for approximately 1–2 mm of wall thickness.

showed them the PCB layout, and they said the mounting holes looked fine from a mechanical standpoint. However, they couldn't verify the electrical design.

We sent the enclosure product link to the machine shop to order

2. Screen Placement

We discussed whether the screen should be mounted on the removable lid or the main enclosure body.

recommended prioritizing accessibility, since we'll likely need to troubleshoot the PCB more often than the screen.

We discussed keeping the screen fixed so we can remove the lid and easily access the PCB without disturbing the display.

The screen can potentially be glued into place after the necessary opening is cut into the enclosure.

3. Ultrasonic Sensor and Servo

I explained that the ultrasonic sensor would be placed on top of the stuffed animal to detect when someone moves their hand over it, simulating petting.

The sensor will connect to the PCB through wires rather than being mounted directly onto the board.

I also explained that the servo will control a tail-wagging mechanism.

Since our previous servo stopped working, I need to order a replacement and test the mechanism.

4. Screen Shipping and Project Timeline

I mentioned that our screen was being shipped from overseas, with an estimated delivery time of around 10 days.

The technician warned that overseas delivery estimates can be unreliable, especially without confirmed tracking information.

I found a similar screen on Amazon that costs more but could arrive sooner. I plan to look into ordering it as a backup.

The machine shop also has a large backlog of research and senior design projects, so they may not be able to start immediately after our parts arrive.

The technician emphasized that if our screen arrives too late, there may not be enough time to finish fabrication before the demo.

5. Next Steps

Send the enclosure link to the machine shop for ordering.

Confirm the PCB fits inside the enclosure.

Order a replacement servo.

Look into purchasing the screen from Amazon.

Finalize the screen mounting position and tail-wagging mechanism.

Bring all physical components to the machine shop so we can begin fitting and fabricating the enclosure.
<img width="356" height="188" alt="image" src="https://github.com/user-attachments/assets/a06f8d72-cd3f-4c6d-8638-9b44f268054c" />



**11/3 PCB Revisions and Progress Demo Follow-up **
Date: November 3rd, 2026

1. KiCad Routing and Checks

Went back through the KiCad schematic and layout. An early check showed zero physical design-rule violations but still had 22 unconnected pads. I worked through the unfinished connections, including parts of the 3.3 V routing, added ground stitching vias, and checked that the board and schematic agreed on the peripheral connections.

The early design also had 0.25 mm traces in parts of the shared 5 V path. I widened the routes supplying the higher-current loads. One of the later layout reviews had a 1.5 mm feeder on the protected 5 V path to the servo and extra vias to connect the power and ground copper.

2. Connector and Fabrication Review

The layout in the October 29 audit was 100 × 80 mm, with two copper layers, four 1/8-inch mounting holes, and a 0.30 mm minimum drill size. I checked J1 for external power, J2 for USB-C, J4 for SWD, J5 for the display, J7 for the servo, J8 for the ultrasonic sensor, and J10 for the external button. I compared J5 against the Elecrow module because the display cable needed to match the actual signal order. J10 was in the schematic and layout but was missing from the reviewed parts list.

By the audited revision, KiCad showed zero errors and zero unconnected pads. Here is the v1 vs v2 implementation of the PCB
<img width="682" height="567" alt="image" src="https://github.com/user-attachments/assets/a813557c-32b4-4ee6-9471-46dc456e064d" />

<img width="545" height="453" alt="image" src="https://github.com/user-attachments/assets/3a3e5715-1773-47a7-8e4e-5ff91d519385" />

3. Servo Failure

Also spent some time following up on why the servo failed during our progress demo, and figured out the need for external power to separate usb rail from peripheral 5v rail. The Python CV prototype sent a command when it detected a face, and the ESP32 used PWM to move the servo. The servo moved at first and then stopped. I spent time checking the Python command, serial connection, PWM output, and signal polarity before finding that the servo itself was damaged. The new version of the board takes external 5 V at J1 and sends it through the fuse and PMOS to the system rail. The HS-311 and HC-SR04 get 5 V from that rail. The AP2112K-3.3 in the reviewed layout provides the logic rail. The host USB VBUS is separate from the external 5 V system rail. I also checked the 470 µF bulk capacitor footprint because the servo can draw a burst of current when it starts moving. For the original AMS1117-3.3 design I estimated how much power the regulator would turn into heat using the input-to-output voltage difference and the assumed logic current.

P_D = (V_in − V_out) × I_load = (5.0 V − 3.3 V) × 0.150 A = 0.255 W

The 150 mA was a design assumption. We later switched to the AP2112K-3.3. The AHCT125 buffer takes the STM32’s outgoing servo PWM and ultrasonic trigger and drives them at 5 V logic levels. For the return path, the HC-SR04 echo goes through a divider that gives about 3.0 V from a nominal 5 V echo. The snooze button has an RC network and a Schmitt-trigger input to clean up the signal. We removed the separate vibration motor and kept the tail as the mechanical feedback.

V_PB0 = V_echo × R_bottom ÷ (R_top + R_bottom)

V_PB0 = 5.0 V × 15.1 kΩ ÷ (10 kΩ + 15.1 kΩ) ≈ 3.008 V

I used the two 5.1 kΩ USB-C pull-downs separately on CC1 and CC2. At ±5%, each should read 5.1 kΩ × (1 ± 0.05), or 4.845–5.355 kΩ, during the unpowered resistance check.



**11/14-11/20 Assembly and Testing **

Started with the STM32F103C8T6 board and left the servo and screen disconnected for the first checks. With only the ST-Link connected, I saw 0 V on the rails in that setup. With the bench supply on, I measured about 5 V and 3.3 V. That gave me a known power setup to use for the rest of bring-up. On November 17 I found that U3 was installed upside down. I corrected its orientation and measured 3.3 V at J4 afterward. J4 is the debug header, with V3V3, SWDIO, SWCLK, ground, and reset. I used the ST-Link V2 and STM32CubeIDE to flash a simple PA1 LED test before trying to run everything on the board.
The ST-Link could program the STM32, but plugging the board into the PC did not show a USB device. I ran an external high-speed clock (HSE) test so I could check the crystal separately from the USB code. Read RCC->CR = 0x00015B83. HSEON was set, which meant my code had asked the oscillator to start. HSERDY stayed clear. That gave me a smaller problem to work on before going back to the USB connection.
Resoldered Y1, then tried replacing the 8 MHz crystal. Checked continuity from OSC_IN to Y1 and C13 and from OSC_OUT to Y1 and C14. I also checked the grounds on the crystal and load capacitors. On the scope I saw about 2 V DC on both oscillator pins and no visible 8 MHz signal. The replacement crystal still gave the same failure in that test. The board originally had 10 pF load capacitors. The intended firmware clock tree used the 8 MHz crystal and PLL ×9 for the 72 MHz system clock, with a 48 MHz clock for USB, and I bumped up to 15pF capacitance which ended up working. Measured 5 V at VBUS and 3.3 V at V3V3. I also recorded PA10 at 3.3 V, PA12 at 2.65 V, and PA11 at about 4.5 mV. The resistance from PA11 to ground was about 1.1 MΩ. PA10 was the USB attach control, PA12 was D+, and PA11 was D−. The PC eventually showed USB Serial Device on COM4 with VID:PID 0483:5740. It appeared and disappeared while I was testing.

For testing the servo the PWM was configured for 50 Hz, which gives a 20 ms period. The compare value sets the pulse width and changes the commanded angle. The servo moved slightly back and forth in the first test, so I had motion to work with before attaching the tail linkage. For the final 72 MHz timer setup I used PSC = 71 and ARR = 19,999. Dividing by PSC + 1 gives a 1 MHz timer tick, so every count is 1 µs. The timer then counts 20,000 ticks per PWM period.
f_PWM = 72 MHz ÷ (72 × 20,000) = 50 Hz
T_PWM = 1 ÷ f_PWM = 20 ms

The 20 ms is the full rising-edge-to-rising-edge period. I adjusted the high time using the compare register when changing the servo angle.

We tested the ultrasonic using PB10 for trigger and PB0 for echo. We powered it from 5 V with a common ground. TIM3 gave me microsecond timing for the return pulse. The travel time is for the sound going out and coming back, so the distance calculation divides by two.

I calculated the distance from the measured echo pulse. As a check, with sound traveling at about 343 m/s, a target at 12 cm gives a round-trip echo of about 700 µs.

d = (v_sound × t_echo) ÷ 2 
t_echo at 12 cm ≈ (2 × 0.12 m) ÷ (343 m/s) ≈ 700 µs

For petting, I polled every 200 ms and required two consecutive readings within 12 cm. A single close reading could come from a brief movement or reflection, so the second reading made it less likely to trigger randomly and we ended up making lots of adjustments to account for sensitivity and jitteriness. 

For our snooze button we traced the external button on J10 to PB1 and checked continuity while working out which header pin went to the button and which went to ground. The final firmware polled PB1 and used a 200 ms software debounce to keep one press from being registered more than once.

For the display, I worked through the SPI/display setup and then got it working. Our drawing code used RGB565 colors, so I had the driver expand those colors into the three bytes per pixel that the ILI9488 takes over SPI. The final SPI setup used 2.25 MHz polling. With three bytes per pixel, repeatedly filling the whole screen takes time. I updated the changed regions of the face and score display so the firmware could leave the rest of the screen alone. The original design called for 18 MHz with DMA and a 100 ms display target. The visual test showed the interface rendered. It did not give me a measured update time for the original requirement. I wrote a test that sent PING first, then RED, GREEN, BLUE, WHITE, and BLACK. It also tried SCORE values of 20, 55, 82, and 100 so I could check more than one score on the display. Initially I did not see the expected response. With the SPI peripheral clock at 72 MHz and the prescaler set to 32, the clock on the display line comes out to 2.25 MHz. I used the dirty-region equation to estimate the amount of pixel data saved by changing a small part of the face.
f_SPI = f_PCLK ÷ prescaler = 72 MHz ÷ 32 = 2.25 MHz
Pixel data saved (%) = (1 − A_dirty ÷ A_screen) × 100%

The 480 × 320 screen has 153,600 pixels. At 3 bytes per pixel and 2.25 MHz, a full-screen transfer takes at least about 1.64 s on the wire. This is a calculation before command and software overhead. It gave me a reason to keep the redraw small. The measured SPI clock and the time for a visible facial update are separate checks.

Regarding the software side, I reviewed the original weighted focus score with Khushi and looked at the training data and self-reported focus labels. We used webcam features like eye aspect ratio and how much of a recent window the eyes appeared closed, plus counts for keyboard and mouse activity and the active app. The final scoring path combined the Random Forest output with the original weighted score, smoothed the result with an exponential moving average, and kept the score between 0 and 100. One issue I looked at was what happens when the camera loses the face. A missing estimate could skew the eye-closure calculation if we treated it as an ordinary reading. I worked on keeping track of missing or stale observations and using the recent window for features like blink duration, eye closure, and head pose. Worked on splitting data by session so nearby rows from the same recording stayed together. With a random split by row, the model could see almost identical readings during training and then get credit for predicting them in testing. I also looked into a per-user baseline for resting eye shape and typing activity.

I also started looking at implementing the parallel processing pipeline. I decided to use PyTorch and Kornia for the CUDA path. The GPU handled image resizing and normalization, then face detection and landmark inference. The newer path used YuNet for face detection and FAN for landmarks. The CPU captured the camera frame, handled timestamps and transfers, and used the returned landmark coordinates to calculate eye aspect ratio, calibrated head pose, and rolling features. The CPU also ran the model and heuristic, collected OS activity, and sent serial updates to the STM32. I also reused pinned host buffers and GPU buffers and brought back the landmark coordinates instead of transferring a whole processed image.


**12/01 Final Assembly and Testing **
At this point we had USB, the display, the ultrasonic sensor, and the servo working in separate tests. I combined them in the STM32 main loop. USB CDC puts incoming bytes in a receive ring buffer. The main loop reads the commands and schedules the next sensor read, state update, and display redraw. TIM2 keeps generating the servo PWM while the loop does that work. The firmware uses four focus states and a separate snooze state. I used hysteresis so a score hovering at a boundary would not cause the face to switch back and forth on every update. The petting and snooze inputs could temporarily change the pet’s behavior while the PC continued sending scores. We fit the Polycase into the stuffed yeti with the PCB on the inside of the lid and the display visible through the cutout on the opposite side. We checked that there was clearance for the servo extension to move the tail, and left the ultrasonic sensor outside near the top so it could see a hand approaching. Routed the sensor wires through their hole and used separate openings for USB and external power. The case also had ventilation slots.

We made sure to check against the R&V requirements and adjusted them to account for the design changes in preparation for the final report
For the following requirements we made these adjustments:
	
DMA display update in ≤100 ms and servo sweep ≥90° in ≤500 ms -> Changed to polling and dirty regions. Used separate alert/petting motion profiles. Kept the original numbers for comparison.
	
USB-C 5 V / 3 A power and 3.3 V ±0.1 V logic under load -> Used a separate external supply and kept host VBUS independent. Kept the 3.3 V stability target.

Everything else was generally within the guidelines
