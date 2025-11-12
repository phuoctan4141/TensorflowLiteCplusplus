#include "object_detector.h"

#include <fstream>
#include <iostream>

using namespace cv;
using namespace std;

ObjectDetector::ObjectDetector(size_t width, size_t height, float threshold)
    : inputWidth(width), inputHeight(height), confidenceThreshold(threshold) {
}

ObjectDetector::~ObjectDetector() {
}

bool ObjectDetector::loadLabels(const string& labelsPath) {
    ifstream in(labelsPath.c_str());
    if (!in.is_open()) {
        cerr << "ERROR: Unable to open labels file: " << labelsPath << endl;
        return false;
    }

    string str;
    while (getline(in, str)) {
        if (str.size() > 0) {
            labels.push_back(str);
        }
    }
    in.close();
    
    cout << "Loaded " << labels.size() << " labels" << endl;
    return true;
}

bool ObjectDetector::loadModel(const string& modelPath) {
    model = tflite::FlatBufferModel::BuildFromFile(modelPath.c_str());
    if (!model) {
        cerr << "ERROR: Failed to load model from: " << modelPath << endl;
        return false;
    }

    tflite::ops::builtin::BuiltinOpResolver resolver;
    tflite::InterpreterBuilder(*model.get(), resolver)(&interpreter);
    
    if (!interpreter) {
        cerr << "ERROR: Failed to create interpreter" << endl;
        return false;
    }

    if (interpreter->AllocateTensors() != kTfLiteOk) {
        cerr << "ERROR: Failed to allocate tensors" << endl;
        return false;
    }

    interpreter->SetAllowFp16PrecisionForFp32(true);
    interpreter->SetNumThreads(4);  // quad core
    
    cout << "Model loaded successfully" << endl;
    return true;
}

bool ObjectDetector::initialize(const string& modelPath, const string& labelsPath) {
    if (!loadLabels(labelsPath)) {
        return false;
    }
    
    if (!loadModel(modelPath)) {
        return false;
    }
    
    return true;
}

void ObjectDetector::detect(Mat& frame) {
    if (!interpreter || frame.empty()) {
        return;
    }

    int camWidth = frame.cols;
    int camHeight = frame.rows;

    // Resize and prepare input
    Mat resizedImage;
    cv::resize(frame, resizedImage, Size(inputWidth, inputHeight));
    memcpy(interpreter->typed_input_tensor<uchar>(0), 
           resizedImage.data, 
           resizedImage.total() * resizedImage.elemSize());

    // Run inference
    if (interpreter->Invoke() != kTfLiteOk) {
        cerr << "ERROR: Inference failed" << endl;
        return;
    }

    // Get output tensors
    const float* detectionLocations = interpreter->tensor(interpreter->outputs()[0])->data.f;
    const float* detectionClasses = interpreter->tensor(interpreter->outputs()[1])->data.f;
    const float* detectionScores = interpreter->tensor(interpreter->outputs()[2])->data.f;
    const int numDetections = *interpreter->tensor(interpreter->outputs()[3])->data.f;

    // Draw detections
    for (int i = 0; i < numDetections; i++) {
        if (detectionScores[i] > confidenceThreshold) {
            int detIndex = (int)detectionClasses[i] + 1;
            
            // Ensure label index is valid
            if (detIndex < 0 || detIndex >= labels.size()) {
                continue;
            }

            float y1 = detectionLocations[4*i] * camHeight;
            float x1 = detectionLocations[4*i+1] * camWidth;
            float y2 = detectionLocations[4*i+2] * camHeight;
            float x2 = detectionLocations[4*i+3] * camWidth;

            Rect rec((int)x1, (int)y1, (int)(x2 - x1), (int)(y2 - y1));
            rectangle(frame, rec, Scalar(0, 0, 255), 2, 8, 0);
            
            string label = format("%s: %.2f", labels[detIndex].c_str(), detectionScores[i]);
            putText(frame, label, Point(x1, y1 - 5), 
                   FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 0, 255), 2, 8, 0);
        }
    }
}

void ObjectDetector::setConfidenceThreshold(float threshold) {
    confidenceThreshold = threshold;
}

float ObjectDetector::getConfidenceThreshold() const {
    return confidenceThreshold;
}