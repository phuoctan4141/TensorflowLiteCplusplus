#include <iostream>
#include <opencv2/opencv.hpp>
#include <ctime>
#include "object_detector.h"

using namespace cv;
using namespace std;

#define MODEL_PATH "models/detect.tflite"
#define LABELS_PATH "models/COCO_labels.txt"
#define VIDEO_PATH "videos/James.mp4"

int main(int argc, char** argv) {
    clock_t start, end;
    double fps = 0;

    // Initialize detector
    ObjectDetector detector(300, 300, 0.5);
    
    if (!detector.initialize(MODEL_PATH, LABELS_PATH)) {
        cerr << "ERROR: Failed to initialize detector" << endl;
        return -1;
    }

    // Open video
    VideoCapture cap(VIDEO_PATH);
    if (!cap.isOpened()) {
        cerr << "ERROR: Unable to open the video: " << VIDEO_PATH << endl;
        return -1;
    }

    cout << "Start grabbing, press ESC on Live window to terminate" << endl;

    Mat frame;
    while (true) {
        cap >> frame;
        if (frame.empty()) {
            cerr << "ERROR: Unable to grab from the video" << endl;
            break;
        }

        start = clock();

        // Detect objects
        detector.detect(frame);

        end = clock();
        fps = (double(end) - double(start)) / double(CLOCKS_PER_SEC);

        // Display FPS
        putText(frame, format("Time to detect: %.2f sec (%.1f FPS)", fps, 1.0/fps),
               Point(10, 20), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(0, 255, 0), 2);

        // Show output
        imshow("Object Detection", frame);

        char key = waitKey(5);
        if (key == 27) break;  // ESC key
    }

    cout << "Closing the video" << endl;
    destroyAllWindows();
    cout << "Bye!" << endl;

    return 0;
}