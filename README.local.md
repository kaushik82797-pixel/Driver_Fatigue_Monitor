# Driver Fatigue & Distraction Safety Monitor

A real-time Computer Vision and Machine Learning system for driver state monitoring (detecting drowsiness, yawning, distraction, and mobile phone usage).

> **Project Status:** Initial setup. Detection modules and model training will be implemented step-by-step.

---

## Project Structure

```text
Mini project/
├── Driver_Fatigue_Distraction_Safety_Monitor_Project_Synopsis.docx  # Project synopsis document
├── .gitignore                         # Excludes datasets, model weights, and virtual envs
├── README.md                          # Project documentation
│
├── backend/                           # FastAPI server & real-time CV engine
│   ├── main.py                        # FastAPI entry point
│   └── requirements.txt               # Backend dependencies
│
├── frontend/                          # Dark-themed web dashboard
│
├── training/                          # Dataset validation and model training
│   ├── config.py                      # State Farm dataset classes (c0-c9) & settings
│   └── validate_and_prep.py           # Dataset validation tool
│
├── datasets/                          # Local dataset storage (Git-ignored)
└── models/                            # Trained weights & checkpoints (Git-ignored)
```

---

## State Farm Distracted Driver Classes

* `c0`: Safe driving
* `c1`: Texting - right hand
* `c2`: Talking on the phone - right ear
* `c3`: Texting - left hand
* `c4`: Talking on the phone - left ear
* `c5`: Operating the radio
* `c6`: Drinking
* `c7`: Reaching behind
* `c8`: Hair and makeup
* `c9`: Talking to passenger
