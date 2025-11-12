#ifndef OBJECT_DETECTOR_H
#define OBJECT_DETECTOR_H

#include <opencv2/opencv.hpp>
#include <tensorflow/lite/interpreter.h>
#include <tensorflow/lite/kernels/register.h>
#include <tensorflow/lite/model.h>
#include <vector>
#include <string>
#include <memory>

class ObjectDetector {
private:
    std::vector<std::string> labels;
    std::unique_ptr<tflite::Interpreter> interpreter;
    std::unique_ptr<tflite::FlatBufferModel> model;
    
    const size_t inputWidth;
    const size_t inputHeight;
    float confidenceThreshold;
    
    bool loadLabels(const std::string& labelsPath);
    bool loadModel(const std::string& modelPath);
    
public:
    ObjectDetector(size_t width = 300, size_t height = 300, float threshold = 0.5);
    ~ObjectDetector();
    
    bool initialize(const std::string& modelPath, const std::string& labelsPath);
    void detect(cv::Mat& frame);
    
    void setConfidenceThreshold(float threshold);
    float getConfidenceThreshold() const;
};

#endif // OBJECT_DETECTOR_H