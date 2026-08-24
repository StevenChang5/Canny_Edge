#include <opencv2/opencv.hpp>
#include <iostream>
#include <chrono>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <functional>

#include <src/utils.h>

#ifdef ENABLE_CUDA
#include <src/cuda.h>
#endif

#define WIDTH 640
#define HEIGHT 480

using namespace std;
using namespace cv;

/***********************************************************
 * Holds the most recently captured frame. The capture thread
 * overwrites it in place (no queueing) so the consumer always
 * works on the latest frame instead of falling behind on stale
 * ones.
***********************************************************/
struct FrameBuffer {
    Mat frame;
    bool has_frame = false;
    mutex mtx;
    condition_variable cv;
};

/***********************************************************
 * Runs on its own thread: continuously reads from the camera
 * and publishes the latest frame to the shared buffer, so a
 * slow processing frame on the main thread never stalls the
 * next camera read.
***********************************************************/
void captureLoop(VideoCapture& cap, FrameBuffer& buf, atomic<bool>& running){
    Mat local_frame;
    while(running.load()){
        cap >> local_frame;
        if(local_frame.empty()){
            running.store(false);
            buf.cv.notify_all();
            break;
        }
        {
            lock_guard<mutex> lock(buf.mtx);
            local_frame.copyTo(buf.frame);
            buf.has_frame = true;
        }
        buf.cv.notify_one();
    }
}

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

    atomic<bool> running(true);
    FrameBuffer buf;
    thread capture_thread(captureLoop, ref(cap), ref(buf), ref(running));

    Mat frame, gray_frame;

    /***********************************************************
     * Pull the latest captured frame and run canny edge detection
     * on it until ESC or spacebar is pressed. Capture happens on
     * its own thread (see captureLoop), decoupled from processing.
    ***********************************************************/
    while(running.load()){
        {
            unique_lock<mutex> lock(buf.mtx);
            buf.cv.wait(lock, [&]{ return buf.has_frame || !running.load(); });
            if(!buf.has_frame){
                break;
            }
            buf.frame.copyTo(frame);
            buf.has_frame = false;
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
            running.store(false);
        }
    }

    running.store(false);
    capture_thread.join();
    cap.release();

    return 0;
}