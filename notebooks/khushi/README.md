# **Lab Notebook**- 11/30/2026
**Summary**: 
- Final work on project
- PCB functional --> need to put into the housing
- We opened the stuffed animal, took out stuffing, mounted PCB board and did final cosmetic touches on the pet
<img width="768" height="1024" alt="92CE4858-F2C6-4A6B-BDDD-81CB9650B5E2_1_105_c" src="https://github.com/user-attachments/assets/3246ec51-af14-4657-adc2-0baa9a6cb13c" />


# Lab Notebook - 11/16/2026
**Topic:** V2 board soldering 

**Summary**: 
- New parts and components came in for PCB
- Noah and I soldered the board completely
- Needed to program ST-Link 

**Next Steps**: 
- Going in tomorrow to start testing with ST-link and fully connected parts. 


# Lab Notebook - 11/10/2026
**Topic:** CPU percentage successfully under 10%
<img width="739" height="120" alt="Screenshot 2026-12-10 at 3 47 19 PM" src="https://github.com/user-attachments/assets/4d6ab920-113f-4128-b818-f56b1f2a54d8" />

**Objective**: Optimize the live inference script to lower camera cpu usage 

**Summary**: 
The Live Inference file was using over 15% cpu because of the vision pipeline, I made the following changes and they resulted in consistent cpu usages of ~1.5-2% (which we can see via telemetry testing)
1. Throttled vision to 8 fps. Face detection used to run on every camera frame (~30 fps). It now runs about 8 times a second.
2. Switched to VIDEO mode. MediaPipe detects the face once, then tracks it, instead of running full detection on every frame.
3. Shrank frames to 320px wide. The model and color conversion process about 4x fewer pixels.
4. Cheaper camera reads. The camera runs at 640x480, 15 fps, and grab() skips unneeded frames without decoding them.


# Lab Notebook - 11/1/2026
**Topic:** CPU / GPU Optimizations 


**Objective**:
Optimize the Python live inference pipeline to guarantee host PC CPU utilization remains strictly under the 10% project constraint without compromising the real-time actuation latency of the STM32-controlled servo tail.

**Procedure**
- Conducted A/B testing on the live_inference.py script comparing baseline execution against software-throttled execution.
- Identified that an artificial time.sleep() command, initially used to cap the framerate at 15 FPS, was heavily inflating latency metrics (pushing loop times to ~66ms while baseline sat at ~16ms).
- Removed the artificial framerate sleep command from the optimized execution mode.
- Replaced the software throttle with native camera resolution downscaling, utilizing OpenCV to drop the webcam capture resolution from 1920x1080 down to 640x480 before feeding arrays into MediaPipe.

**Results**
- Removing the blocking sleep commands immediately restored real-time responsiveness and loop latency.
- The smaller 640x480 frame size inherently reduced the array processing overhead for the Face Mesh landmark extraction.
- Processor telemetry tracked via psutil confirmed that the Apple M4 Pro CPU utilization remained well below the 10% upper limit during continuous operation.

**Conclusion**:
The pipeline now successfully satisfies the host PC efficiency requirement through hardware-level resolution downscaling rather than software-level time delays. This setup ensures stable A/B test telemetry for the final project report while maintaining the low-latency response required for the hybrid heuristic/ML focus ensemble.

# Lab Notebook - 10/27/2026
<img width="652" height="154" alt="Screenshot 2026-12-10 at 3 46 20 PM" src="https://github.com/user-attachments/assets/af5efc1e-e51a-4404-8f4f-4b2cd30c32c7" />
**Topic:** Data Collection, Model Training & Live Iterations (Part 2) 

Logged a mathematically balanced dataset of 40 additional samples to inject contrast between high-focus coding sessions and low-focus distracted states. Training on this updated dataset improved model accuracy significantly, achieving an $R^2$ score of 0.52 and a Mean Absolute Error of 17.16. Extracted feature importances confirmed the Random Forest model successfully fuses physical engagement (keystrokes weighted at 54.4%) with visual fatigue (PERCLOS weighted at 21.6%).

**Live Inference & Validation**
When testing live, performance accuracy increased noticeably, particularly in identifying outlier scores. 
1. **Dynamic Range:** The model is much better at capturing extreme variance. Previously, predictions were clustered around average values, but the system now accurately outputs scores lower than 20 and higher than 80.
2. **Architecture Validation:** The accurate distribution and expected feature weights validate that the pipeline logic is sound.



# Lab Notebook - 10/19/2026

**Topic:** Data Collection, Model Training & Live Iterations<img width="729" height="139" alt="Screenshot 2026-12-10 at 3 46 49 PM" src="https://github.com/user-attachments/assets/ede983a5-dfe7-4c6f-9f73-bac47c876596" />


Completed a 2-hour data session capturing three focus states: very focused, zero focus, and mixed. The logger recorded all 6 features alongside the `focus_score`. The baseline Random Forest model trained on this cleaned data achieved an $R^2$ of ~4% (values were changing though).

**Live Inference Iterations**
Initial live testing clustered scores too tightly (15-40) and would never score over ~50. I updated `live_inference.py` to use a hybrid scoring system:
1. **ML Score (40%):** Personalized Random Forest prediction; highly responsive to active input.
2. **Logical Base Score (60%):** Heuristic baseline that penalizes high PERCLOS and rewards productive apps (e.g., VS Code) even if keystrokes drop while reading code.
3. **EMA Smoothing:** An Exponential Moving Average filter applied to the blended score to prevent erratic UI and hardware jumps.

Current Status: The model now outputs a wider, accurate score distribution. Minor tuning will continue during real-world use

--------

# Lab Notebook - 10/16/2026
**Topic: ## Architecture & ML Pipeline Initialization**
<img width="584" height="694" alt="Screenshot 2026-12-10 at 3 45 06 PM" src="<img width="601" height="151" alt="Screenshot 2026-12-10 at 3 45 56 PM" src="https://github.com/user-

This portion bridges the core software architecture and machine learning pipeline to transition the desktop companion from a basic heuristic formula to a data-driven Random Forest regression model.

Core Scripts
data_logger.py: This is the file that captures the data for the model. It runs in the background to capture peripheral telemetry and self-reported focus scores via UI pop-ups, saving them to synchronized CSVs.
train_model.py: Supervised learning script that ingests the logged CSVs, performs feature encoding, trains the Random Forest Regressor, and saves the serialized model binary.
live_inference.py: The live execution script that loads the trained model, smooths the predictions via an EMA filter, and streams the final focus scores over serial to the STM32 microcontroller.
Sensor Modules
vision_pipeline.py: Called by the main scripts to process webcam frames using MediaPipe, calculating Eye Aspect Ratio (EAR) and rolling Percentage of Eye Closure (PERCLOS).
desktop_pipeline.py: Called by the main scripts to asynchronously track keystroke volume, mouse clicks, and the active macOS application using background threads.

# Lab Notebook - 10/11/2026
**Topic:** ## Post Design Review Complexity Iterations

Goals: 
* Following design review feedback, we have decided to come up with additional software complexities for this project so that we have more ownership, originality, and market competetiveness.
* We wanted to come up with 2-3 more ways for us to increase software complexity to our project. 
  
Session Summary: 
* Michael came up with: Supervised Machine Learning (Model Training): Instead of using our current hardcoded weighting equation to calculate the focus score, we plan to train a lightweight supervised machine learning model, such as a Random Forest Regressor. We will collect our own training data by logging our sensor telemetry alongside self-reported ground-truth labels. This adds algorithmic depth to the project while safely keeping the host application under our strict 10% CPU limit.
* Noah came up with: Concurrent C++ Architecture: To improve our software's architectural rigor, we will transition from a single, sequential loop into a concurrent, multi-threaded design. By separating vision ingestion, OS telemetry tracking, and USB packet dispatching into independent asynchronous processes, we can eliminate blocking delays and make the entire system highly reactive without overcomplicating the firmware.
* I came up with: Python GPU-Accelerated Vision Pipeline:To bypass our strict 10% CPU load limit while extracting deeper behavioral metrics, we plan to shift our face and attention tracking from the host CPU to a dedicated GPU acceleration pipeline using CUDA-enabled PyTorch or MediaPipe. Processing video frames directly in GPU memory allows us to extract continuous metrics like 3D head pose and blink dynamics (PERCLOS) at a high framerate without throttling the user's computer. This introduces advanced computer vision and hardware acceleration to our software stack while keeping host CPU utilization near 0%.

  
**Next Steps:**
1. Reach out to Gruev for approval and thoughts on our ideas. 


# Lab Notebook - 10/01/2026

**Topic:** Design Document Visual Aids
**Author:** Khushi Murthy

---

Goals: 
* Create a visual aid graphic for the design doc + future reference
  
Session Summary: 
* Decided where to place the seperate subsystem.
* Button on the top was a big design choice so the user can easily hit the button for snoozing (like a typical alarm clock)
* Graphic:
* <img width="643" height="420" alt="Screenshot 2026-10-06 at 10 57 19 PM" src="https://github.com/user-attachments/assets/af9614c3-9f84-4db1-8f4e-05c3be8244d3" />

  
**Next Steps:**
1. Finish Design Document with group before deadline
