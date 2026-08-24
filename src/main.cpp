#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include <vector>

#include <src/utils.h>

#ifdef ENABLE_CUDA
#include <src/cuda.h>
#endif

#define WIDTH 640
#define HEIGHT 480

using namespace std;
using namespace cv;

int main(int argc, char* argv[]) {
    /***********************************************************
     * Retrieve command line arguments
    ***********************************************************/
    float sigma;
    int minVal;
    int maxVal;
    bool use_cuda = false;
    bool show_steps = false;
    vector<string> values;

    for(int i = 1; i < argc; i++){
        string arg = argv[i];

        if(arg == "-c"){
            #ifdef ENABLE_CUDA
                use_cuda = true;
            #else
                fprintf(stderr, "ERROR: cuda not enabled\n");
                exit(0);
            #endif
        }
        else if(arg == "-s"){
            show_steps = true;
        }
        else{
            values.push_back(arg);
        }
    }

    if(values.size() != 3){
        fprintf(stderr, "USAGE: %s sigma minVal maxVal\n", argv[0]);
        fprintf(stderr, "   sigma: Standard deviation used for the gaussian blurring kernel\n");
        fprintf(stderr, "   minVal: The minimum threshold value used for hysteresis\n");
        fprintf(stderr, "           Must be in the range of [0,255]\n");
        fprintf(stderr, "   maxVal: The maximum threshold value used for hysteresis\n");
        fprintf(stderr, "           Must be in the range of [0,255]\n");
        exit(0);
    }

    sigma = stof(values[0]);
    minVal = stoi(values[1]);
    maxVal = stoi(values[2]);
    

    if(maxVal <= minVal){
        fprintf(stderr, "ERROR: minVal must be less than maxVal\n");
        exit(0);
    }

    if(minVal < 0 or minVal > 255){
        fprintf(stderr, "ERROR: minVal must be in the range of [0,255]");
        exit(0);
    }

    if(maxVal < 0 or maxVal > 255){
        fprintf(stderr, "ERROR: maxVal must be in the range of [0,255]");
        exit(0);
    }

    VideoCapture cap;

    if(!cap.open(0)){
        cout << "ERROR: Failed to open camera" << endl;
        return -1;
    }
    cap.set(CAP_PROP_FRAME_WIDTH, WIDTH);
    cap.set(CAP_PROP_FRAME_HEIGHT, HEIGHT);

    Mat frame, gray_frame;

    /***********************************************************
     * Continuously capture frames and run canny edge detection
     * on the live video stream until ESC or spacebar is pressed
    ***********************************************************/
    while(true){
        cap >> frame;
        if(frame.empty()){
            break;
        }
        cvtColor(frame, gray_frame, COLOR_BGR2GRAY);

        if(use_cuda){
            #ifdef ENABLE_CUDA
                cuda_canny(gray_frame.data, sigma, minVal, maxVal, gray_frame.rows, gray_frame.cols, show_steps);
            #else
                fprintf(stderr, "ERROR: cuda not found on device\n");
                exit(0);
            #endif
        }
        else{
            canny(gray_frame.data, sigma, minVal, maxVal, gray_frame.rows, gray_frame.cols, show_steps);
        }

        int key = waitKey(1);
        if(key == 27 || key == 32){
            break;
        }
    }

    cap.release();

    return 0;
}