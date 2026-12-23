* [ ] 

# PantryPilot --- Master Engineering Prompt

**Project:** PantryPilot --- AI-Powered Form Detection & Browser
Automation Platform
**Primary objective:** Build an intelligent application that takes
pictures of physical Pantry forms, detects selected options using a
pretrained CNN-based deep learning architecture, converts those
selections into structured data, and automatically fills the
corresponding online forms through browser automation.

The system must support multiple images in a batch, maintain a
persistent record of every processed form, learn from newly provided and
verified training data, and provide real-time visibility into the
automation process.

---

# 1. Core Functional Requirements

Build PantryPilot as a complete, modular, production-oriented software
application.

The application must support this workflow:

1. A user opens PantryPilot on a mobile, tablet, or desktop device.
2. The user captures multiple Pantry form pictures using the device
   camera or uploads existing pictures.
3. Each uploaded picture represents one individual form and must be
   treated as one independent database entry.
4. The application displays small image previews below the
   capture/upload button, arranged horizontally, with a cross button at
   the top-right corner of each preview to remove that particular
   image.
5. Once the user has finished uploading all pictures, they initiate
   batch processing.
6. The system checks whether the currently deployed deep learning model
   is ready and whether retraining is required.
7. The system processes the images using the approved trained model.
8. It detects selected checkboxes, radio buttons, and other relevant
   form options.
9. It converts the detected selections into structured JSON data.
10. It maps the extracted information to the corresponding online form.
11. It launches browser automation and fills the forms sequentially.
12. The frontend displays real-time progress, including:
    - Filling form for user 1.
    - Filling form for user 2.
    - Filling form for user 3.
13. The system records every processed form and maintains cumulative
    statistics.

The application must support additional Pantry form templates and online
form URLs in the future without requiring a complete architectural
redesign.

---

# 2. Deep Learning Architecture

Do not build a basic image classification model from scratch. Use
pretrained models and transfer learning.

## 2.1 Architecture selection

Evaluate these pretrained architectures:

- EfficientNet-B0
- ResNet50
- MobileNetV3
- A suitable YOLO-based object detection architecture, if required for
  locating individual form fields.

**Recommended starting architecture: EfficientNet-B0 for
checkbox/radio-option classification.**

Reasons:

- Strong feature extraction capabilities.
- Relatively lightweight.
- Suitable for transfer learning.
- Good balance between computational requirements and accuracy.

A single image classifier is not sufficient for the complete task. The
system must locate form fields, identify their labels, and determine
whether each option is selected.

## 2.2 Proposed computer vision pipeline

### Stage 1: Image preprocessing

Implement:

- Image resizing and orientation correction.
- Perspective correction and document alignment.
- Noise removal.
- Image normalization.
- Contrast enhancement.
- Handling for different lighting conditions and camera angles.
- Validation for blurry, incomplete, or unsupported images.

### Stage 2: Form and field detection

Identify:

- Form boundaries.
- Question sections.
- Checkboxes.
- Radio buttons.
- Text fields.
- Relevant option labels.

Use an appropriate object-detection or document-layout model where
necessary. Do not assume that EfficientNet alone can locate every field.

### Stage 3: Selection classification

Use a pretrained CNN, preferably EfficientNet-B0, to classify individual
option crops into:

- Selected.
- Not selected.
- Uncertain / ambiguous.

The model must distinguish between checked, unchecked, partially marked,
crossed, and unclear options.

### Stage 4: Text recognition

Use OCR to read question labels, option descriptions, and other relevant
text. Keep OCR separate from the CNN classifier so that each component
can be evaluated and improved independently.

### Stage 5: Structured information extraction

Convert detected results into a consistent JSON format.

Example:

```json
{
  "form_id": "FORM_001",
  "detected_fields": [
    {
      "question": "Preferred Pantry Service",
      "options": [
        {
          "label": "Food Assistance",
          "selected": true,
          "confidence": 0.98
        },
        {
          "label": "Clothing Assistance",
          "selected": false,
          "confidence": 0.96
        }
      ]
    }
  ]
}
```

Validate extracted data before browser automation begins.

## 2.3 Training strategy

Implement transfer learning using pretrained CNN weights.

### A. Initial training

- Train using the available labeled Pantry form dataset.
- Split data into training, validation, and testing sets.
- Avoid data leakage by ensuring images from the same original form or
  capture session do not appear across multiple splits.
- Use appropriate data augmentation.
- Apply early stopping.
- Save the best-performing model checkpoint.
- Track training loss, validation loss, precision, recall, F1-score,
  and accuracy.
- Save training metadata and model versions.

### B. Continuous learning

The application should support learning from newly uploaded and verified
images.

Do not blindly train on every production image. An uploaded image is not
automatically a correctly labeled training example.

Implement this feedback mechanism:

1. New images are processed using the currently deployed model.
2. Predictions and confidence scores are stored.
3. Low-confidence predictions are flagged for human review.
4. Corrected or verified predictions can become new training samples.
5. When sufficient new labeled data is available, initiate incremental
   fine-tuning or scheduled retraining.
6. Evaluate the new model against the existing model.
7. Deploy the new model only if it meets defined evaluation criteria.
8. Preserve earlier model versions to support rollback.

## 2.4 Training before batch automation

When the user clicks the final **Start Processing** button:

1. Check whether an initial trained model exists.
2. If no trained model exists, train it using the available labeled
   training dataset.
3. If a newer verified training dataset is available, evaluate whether
   retraining is required.
4. Complete training and evaluation when necessary.
5. Load the best validated model.
6. Begin processing the submitted images.
7. Start browser automation only after extraction and validation are
   complete.

Do not retrain unnecessarily for every batch if the existing model is
already trained and no meaningful new labeled data is available.

Expose training status in the frontend:

- Checking model.
- Preparing dataset.
- Training model.
- Evaluating model.
- Loading trained model.
- Processing forms.
- Starting browser automation.

If no labeled dataset exists, do not fabricate training results. Build
the dataset and annotation infrastructure and clearly report what data
is required.

---

# 3. Backend Architecture --- FastAPI

Use Python and FastAPI for the backend.

Follow clean architecture principles, separation of concerns, dependency
injection, reusable services, and proper error handling.

## 3.1 Technology stack

- Python 3.11+
- FastAPI
- PyTorch
- Torchvision
- OpenCV
- Pillow
- Pydantic
- SQLAlchemy or Supabase Python SDK
- Celery or an equivalent background-job system if needed
- Redis for job coordination and progress management
- WebSockets or Server-Sent Events for live progress updates
- Pytest for testing

Use a separate worker process for computationally expensive training and
image processing. Do not block FastAPI request handlers while training a
model or processing an entire batch.

## 3.2 Recommended project structure

```text
pantrypilot/
│
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   ├── security.py
│   │   │   ├── logging.py
│   │   │   └── exceptions.py
│   │   │
│   │   ├── api/
│   │   │   └── v1/
│   │   │       ├── routes/
│   │   │       │   ├── upload.py
│   │   │       │   ├── processing.py
│   │   │       │   ├── training.py
│   │   │       │   ├── automation.py
│   │   │       │   └── analytics.py
│   │   │       └── router.py
│   │   │
│   │   ├── models/
│   │   │   ├── cnn_model.py
│   │   │   ├── field_detector.py
│   │   │   └── model_loader.py
│   │   │
│   │   ├── ml/
│   │   │   ├── preprocessing/
│   │   │   │   ├── image_processor.py
│   │   │   │   └── perspective.py
│   │   │   ├── training/
│   │   │   │   ├── trainer.py
│   │   │   │   ├── dataset.py
│   │   │   │   ├── augmentation.py
│   │   │   │   └── evaluation.py
│   │   │   ├── inference/
│   │   │   │   ├── predictor.py
│   │   │   │   └── postprocessor.py
│   │   │   └── versioning/
│   │   │       └── registry.py
│   │   │
│   │   ├── services/
│   │   │   ├── upload_service.py
│   │   │   ├── form_detection_service.py
│   │   │   ├── form_mapping_service.py
│   │   │   ├── training_service.py
│   │   │   ├── automation_service.py
│   │   │   └── analytics_service.py
│   │   │
│   │   ├── integrations/
│   │   │   ├── supabase/
│   │   │   │   ├── client.py
│   │   │   │   └── repository.py
│   │   │   └── browser/
│   │   │       ├── puppeteer_runner.py
│   │   │       └── browser_manager.py
│   │   │
│   │   ├── schemas/
│   │   │   ├── form.py
│   │   │   ├── training.py
│   │   │   └── automation.py
│   │   │
│   │   ├── workers/
│   │   │   ├── training_worker.py
│   │   │   └── processing_worker.py
│   │   │
│   │   └── utils/
│   │       ├── file_validation.py
│   │       └── id_generator.py
│   │
│   ├── tests/
│   ├── checkpoints/
│   ├── datasets/
│   ├── scripts/
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
│
├── frontend/
│
├── automation/
│   ├── package.json
│   ├── src/
│   │   ├── browser.ts
│   │   ├── form_filler.ts
│   │   ├── form_mapper.ts
│   │   └── progress.ts
│   └── tests/
│
├── docs/
├── docker-compose.yml
├── .gitignore
└── README.md
```

Do not put all business logic inside `main.py` or a single API route.

---

# 4. Database Integration --- Supabase

Integrate Supabase for persistent storage.

I will provide Supabase credentials separately. Build the integration so
that I only need to add the environment variables.

Example environment variables:

```env
SUPABASE_URL=
SUPABASE_SERVICE_ROLE_KEY=
SUPABASE_ANON_KEY=
```

Never expose the service role key in frontend code. Use Supabase Storage
for uploaded images and Supabase Postgres for application records.

## 4.1 Database schema

Create the following tables.

### Table: `form_entries`

- `id`: UUID, primary key.
- `batch_id`: UUID.
- `image_path`: TEXT.
- `detected_data`: JSONB.
- `confidence_score`: FLOAT.
- `processing_status`: TEXT.
- `automation_status`: TEXT.
- `model_version`: TEXT.
- `created_at`: TIMESTAMPTZ.
- `completed_at`: TIMESTAMPTZ.

Every image must create one independent form entry.

### Table: `processing_batches`

- `id`: UUID, primary key.
- `total_forms`: INTEGER.
- `processed_forms`: INTEGER.
- `successful_forms`: INTEGER.
- `failed_forms`: INTEGER.
- `status`: TEXT.
- `created_at`: TIMESTAMPTZ.
- `completed_at`: TIMESTAMPTZ.

### Table: `model_versions`

- `id`: UUID.
- `version`: TEXT.
- `architecture`: TEXT.
- `accuracy`: FLOAT.
- `precision`: FLOAT.
- `recall`: FLOAT.
- `f1_score`: FLOAT.
- `dataset_version`: TEXT.
- `deployed`: BOOLEAN.
- `created_at`: TIMESTAMPTZ.

### Table: `automation_logs`

- `id`: UUID.
- `form_entry_id`: UUID.
- `event_type`: TEXT.
- `message`: TEXT.
- `status`: TEXT.
- `created_at`: TIMESTAMPTZ.

Also implement appropriate foreign keys, indexes, Row Level Security
policies, and access controls.

## 4.2 Form counting

Every uploaded image is one form entry.

Example: If the user uploads 15 images:

- Total forms: 15.
- Successfully processed: 12.
- Failed: 2.
- Awaiting review: 1.

The dashboard must maintain:

- Total forms processed in the current batch.
- Lifetime total forms processed across all batches.

Use database-backed counts rather than relying on frontend state. Only
count a form as successfully completed after the relevant processing and
automation stages have succeeded.

---

# 5. Browser Automation --- Puppeteer

Use Puppeteer for browser automation.

The automation engine should be implemented as a separate Node.js and
TypeScript service and communicate with the FastAPI backend.

The user will provide the target online form URL. Make the URL and field
mapping configurable rather than hardcoded.

## 5.1 Automation workflow

For every extracted form:

1. Receive validated JSON from the backend.
2. Open the configured target form URL.
3. Identify the corresponding input fields using configured selectors
   and mappings.
4. Fill text fields.
5. Select the appropriate radio buttons.
6. Check the appropriate checkboxes.
7. Handle dropdown menus.
8. Validate that entered values match the extracted data.
9. Capture a screenshot or execution record.
10. Submit the form only after validation and user authorization.
11. Record the result in Supabase.

Process forms sequentially by default to avoid conflicts and make
debugging easier.

## 5.2 Live automation updates

The frontend must display real-time progress.

Example:

```text
Batch #001

[✓] Filling form for User 1
[✓] Filling form for User 2
[⏳] Filling form for User 3
[ ] Waiting for User 4

Progress: 2 / 4 completed
```

Each form should have its own status:

- Pending
- Detecting
- Validating
- Filling
- Ready for submission
- Submitted
- Failed
- Requires review

Use WebSockets or Server-Sent Events to stream progress updates from the
backend.

Puppeteer must run in the backend automation worker, not directly in the
frontend browser.

Implement screenshots, error logs, retry mechanisms, and timeout
handling.

Never silently submit a form when field mapping is ambiguous or
validation fails. Allow manual review and confirmation before final
submission.

---

# 6. Frontend Architecture

Build a modern, professional, responsive frontend.

Recommended stack:

- React.js
- TypeScript
- Vite
- Tailwind CSS
- React Router
- TanStack Query
- Zustand or Redux Toolkit
- Lucide React icons

The interface should feel like a modern SaaS application rather than a
basic academic project.

## 6.1 Main dashboard

Create a dashboard with:

- Total forms processed.
- Forms processed today.
- Total successful submissions.
- Failed submissions.
- Current model version.
- Current model accuracy.
- Recent processing activity.

Use attractive but restrained cards, clear typography, responsive
layouts, and charts where useful. Display actual database values rather
than mock statistics.

## 6.2 Form upload interface

The upload screen must be optimized for mobile and tablet devices
because users will primarily use their device cameras.

### Camera/upload button

- Large, prominent button.
- Support opening the device camera.
- Support uploading existing images.
- Allow multiple images.
- Support JPG, JPEG, PNG, and WebP.
- Provide clear feedback for unsupported files and upload errors.

### Image preview section

After capturing images, display small thumbnail previews immediately
below the camera/upload button.

Requirements:

- Arrange thumbnails horizontally.
- Allow horizontal scrolling when there are many images.
- Keep thumbnail dimensions small.
- Display a small cross/remove icon at the top-right corner of each
  thumbnail.
- Clicking the cross should remove only that particular image.
- Display an image counter, such as `12 images selected`.
- Do not render large full-size images in the upload interface.

### Batch processing button

Add a prominent button:

`Start Processing`

After clicking it:

- Prevent accidental duplicate submissions.
- Show training and processing stages.
- Display progress.
- Show individual form statuses.
- Display errors and warnings.

## 6.3 Suggested frontend pages

1. Dashboard
2. Capture & Upload Forms
3. Processing Monitor
4. Automation History
5. Model Training & Performance
6. Settings

---

# 7. API Design

Create versioned REST API endpoints.

```text
POST   /api/v1/forms/upload
GET    /api/v1/forms
GET    /api/v1/forms/{form_id}

POST   /api/v1/batches
GET    /api/v1/batches
GET    /api/v1/batches/{batch_id}

POST   /api/v1/training/start
GET    /api/v1/training/status

POST   /api/v1/processing/start
GET    /api/v1/processing/{batch_id}/status

POST   /api/v1/automation/start
GET    /api/v1/automation/{batch_id}/status

GET    /api/v1/analytics/summary
GET    /api/v1/analytics/form-count
```

Real-time progress endpoint:

```text
WS /api/v1/ws/batches/{batch_id}
```

Use Pydantic request and response schemas. Implement proper HTTP status
codes, input validation, centralized exception handling, structured
logging, and API documentation.

---

# 8. End-to-End Processing Workflow

```text
USER OPENS PANTRYPILOT
          |
          v
CAPTURE / UPLOAD MULTIPLE FORM IMAGES
          |
          v
DISPLAY SMALL IMAGE PREVIEWS
          |
          v
USER CLICKS START PROCESSING
          |
          v
CHECK TRAINED MODEL
          |
          v
IS RETRAINING REQUIRED?
       /       \
     YES        NO
      |          |
      v          |
TRAIN MODEL      |
      |          |
      v          |
EVALUATE MODEL   |
      |          |
      v          |
LOAD BEST MODEL  |
       \        /
          v
   IMAGE PREPROCESSING
          |
          v
   FORM / FIELD DETECTION
          |
          v
   CNN OPTION CLASSIFICATION
          |
          v
   OCR AND STRUCTURED EXTRACTION
          |
          v
   VALIDATE DETECTED ANSWERS
          |
          v
   SAVE FORM ENTRIES IN SUPABASE
          |
          v
   START PUPPETEER AUTOMATION
          |
          v
   FILL AND VALIDATE FORM 1
          |
          v
   AUTHORIZE AND SUBMIT FORM 1
          |
          v
   FILL AND PROCESS FORM 2, 3, 4...
          |
          v
   UPDATE DATABASE AND LIVE PROGRESS
          |
          v
   UPDATE DASHBOARD STATISTICS
          |
          v
      BATCH COMPLETED
```

---

# 9. Model Evaluation and Monitoring

Implement an evaluation pipeline.

Track:

- Training accuracy.
- Validation accuracy.
- Test accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Inference time per image.

Do not use accuracy as the only performance metric.

Pay particular attention to false positives, where an unchecked option
is incorrectly classified as selected.

The system should flag low-confidence predictions for manual review
instead of automatically submitting potentially incorrect answers.

---

# 10. Security and Reliability

Follow production-oriented engineering practices.

- Validate all uploaded files.
- Limit file size.
- Restrict accepted file types.
- Secure API endpoints.
- Protect Supabase credentials.
- Use environment variables.
- Implement appropriate CORS settings.
- Add rate limiting.
- Avoid exposing sensitive form data in application logs.
- Implement retry and failure recovery.
- Avoid duplicate form submissions through idempotency controls.
- Store audit logs.
- Add appropriate authentication and authorization.
- Implement safe session handling for browser automation.
- Use secure storage policies and appropriate retention controls for
  uploaded images and screenshots.

---

# 11. Development and Execution Requirements

Create a complete README with:

- Project overview.
- Architecture explanation.
- Technology stack.
- Installation instructions.
- Environment variable setup.
- Database setup.
- Model training instructions.
- Backend execution.
- Frontend execution.
- Puppeteer execution.
- Docker setup.
- Testing instructions.

Example commands:

```bash
# Backend
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload

# Frontend
cd frontend
npm install
npm run dev

# Automation
cd automation
npm install
npm run dev
```

Also provide a Docker Compose configuration for the backend, frontend,
Redis, and worker services where appropriate.

---

# 12. Additional Features

Implement the following capabilities as part of the application.

## 12.1 AI confidence review

- Display extracted answers before automation.
- Highlight uncertain predictions.
- Allow a user to correct detected selections.
- Store verified corrections as potential training samples.
- Require confirmation before submitting forms with ambiguous or
  low-confidence fields.

## 12.2 Multiple form templates

- Support different Pantry form layouts.
- Associate each template with its corresponding target URL.
- Store field labels, selectors, and mapping configuration.
- Allow new templates to be added without changing the core ML
  pipeline.

## 12.3 Automation screenshots

- Capture screenshots of completed browser forms.
- Associate screenshots with the corresponding form entry.
- Store them securely.
- Make them accessible from the automation history page.
- Avoid exposing sensitive data in screenshots beyond authorized
  users.

## 12.4 Advanced analytics

- Track model performance.
- Track processing speed.
- Track submission success rates.
- Track failures by category.
- Display batch-level and lifetime statistics.

---

# 13. Implementation Instructions for the AI Coding Agent

Follow these instructions strictly:

1. First, inspect the complete project requirements and design the
   architecture.
2. Explain why the selected pretrained CNN architecture is appropriate.
3. Build the project structure before implementing business logic.
4. Implement the deep learning training and inference pipeline.
5. Implement FastAPI backend services.
6. Implement Supabase integration, including database schema and
   storage.
7. Implement the Puppeteer automation service.
8. Implement the responsive frontend.
9. Connect all components through well-defined APIs.
10. Implement real-time progress updates.
11. Test the complete end-to-end workflow.
12. Document the entire application.

Do not produce a frontend-only mockup or a collection of disconnected
code snippets.

Build actual working integrations between the frontend, backend, ML
pipeline, database, and browser automation engine.

Do not use hardcoded predictions, dummy form counts, simulated model
accuracy, or fake successful submissions.

If training data is not available, create the dataset-loading and
annotation infrastructure, and clearly explain what labeled data is
required before actual training can begin.

If the target form URL or its field structure is not yet available,
build a configurable mapping mechanism and use a clearly identified test
form for development.

Implement in small, testable stages. After each stage, run the relevant
tests, resolve errors, and document what is complete versus what remains
blocked by missing credentials, datasets, or target-form details.

## Final Objective

Deliver a fully functional PantryPilot application where a user can
capture multiple Pantry forms, have the AI understand their selected
options, review extracted information, automatically populate the
corresponding online forms, and track every processed form through a
persistent database-backed dashboard.

The finished application must be modular, maintainable, testable,
secure, responsive, and designed for future expansion.
