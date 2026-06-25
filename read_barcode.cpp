#include <fstream>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include "decoding.h"

using namespace cv;
using namespace std;

struct ColorCode { Vec3b bgr; int value; };
static const vector<ColorCode> LEGAL_COLORS = {
    {{0,   0,   0  }, 0},
    {{255, 0,   0  }, 1},
    {{0,   255, 0  }, 2},
    {{255, 255, 0  }, 3},
    {{0,   0,   255}, 4},
    {{255, 0,   255}, 5},
    {{0,   255, 255}, 6},
    {{255, 255, 255}, 7}
};

int classifyColor(const Vec3d& avg) {
    double bestDist = 1e18; int bestValue = -1;
    for (const auto& c : LEGAL_COLORS) {
        double db=avg[0]-c.bgr[0], dg=avg[1]-c.bgr[1], dr=avg[2]-c.bgr[2];
        double dist = db*db+dg*dg+dr*dr;
        if (dist < bestDist) { bestDist=dist; bestValue=c.value; }
    }
    return bestValue;
}

Vec3d averagePatch(const Mat& img, Point2d center, int radius=1) {
    int x0=max(0,(int)round(center.x)-radius), y0=max(0,(int)round(center.y)-radius);
    int x1=min(img.cols-1,(int)round(center.x)+radius);
    int y1=min(img.rows-1,(int)round(center.y)+radius);
    Vec3d sum(0,0,0); int count=0;
    for (int y=y0;y<=y1;y++) for (int x=x0;x<=x1;x++) {
        Vec3b px=img.at<Vec3b>(y,x);
        sum[0]+=px[0]; sum[1]+=px[1]; sum[2]+=px[2]; count++;
    }
    return sum/count;
}

bool isMissingBlockCell(int row, int col) {
    return (row<6&&col<6)||(row>=41&&col<6)||(row>=41&&col>=41);
}

vector<Point2f> findMarkersByContour(const Mat& img, ofstream& log) {
    log << "findMarkers: isolating blue channel\n"; log.flush();

    // Blue marker pixels: high B, low R, low G
    Mat blueMask(img.size(), CV_8UC1, Scalar(0));
    for (int y=0;y<img.rows;y++)
        for (int x=0;x<img.cols;x++) {
            Vec3b px=img.at<Vec3b>(y,x);
            if (px[0]>120 && px[1]<100 && px[2]<100)
                blueMask.at<uchar>(y,x)=255;
        }

    // connecting ring gaps
    Mat kernel=getStructuringElement(MORPH_ELLIPSE,Size(5,5));
    dilate(blueMask,blueMask,kernel,Point(-1,-1),2);

    log << "findMarkers: finding contours\n"; log.flush();
    vector<vector<Point>> contours;
    findContours(blueMask,contours,RETR_EXTERNAL,CHAIN_APPROX_SIMPLE);
    log << "Total contours: " << contours.size() << "\n"; log.flush();

    
    double minArea = 1000;   // at least ~35px radius
    double maxArea = 80000;  // at most ~160px radius
    double minCirc = 0.4;    // circularity threshold

    struct Candidate { Point2f centre; double area; double circ; };
    vector<Candidate> candidates;

    for (auto& c : contours) {
        double area = contourArea(c);
        if (area < minArea || area > maxArea) continue;

        double perim = arcLength(c, true);
        if (perim < 1) continue;
        double circ = 4.0 * CV_PI * area / (perim * perim);

        if (circ < minCirc) continue;

        Moments M = moments(c);
        if (M.m00 == 0) continue;
        Point2f centre((float)(M.m10/M.m00),(float)(M.m01/M.m00));

        candidates.push_back({centre, area, circ});
        log << "  candidate: ("<<centre.x<<","<<centre.y
            <<") area="<<area<<" circ="<<circ<<"\n";
    }

    log << "Circular candidates: " << candidates.size() << "\n"; log.flush();

    if (candidates.size() < 3) {
        log << "Not enough circular candidates.\n";
        return {};
    }

    // Sorting by area descending
    sort(candidates.begin(), candidates.end(),
         [](const Candidate& a, const Candidate& b){ return a.area > b.area; });
    candidates.resize(3);

    vector<Point2f> pts;
    for (auto& c : candidates) pts.push_back(c.centre);

    // Finding right-angle corner (bottom-left)
    int rightAngleIdx=0; double bestDot=1e9;
    for (int i=0;i<3;i++) {
        int j=(i+1)%3, k=(i+2)%3;
        Point2f v1=pts[j]-pts[i], v2=pts[k]-pts[i];
        double dot=fabs(v1.x*v2.x+v1.y*v2.y)/(norm(v1)*norm(v2));
        if (dot<bestDot){bestDot=dot;rightAngleIdx=i;}
    }

    Point2f bl=pts[rightAngleIdx];
    vector<Point2f> others;
    for (int i=0;i<3;i++) if(i!=rightAngleIdx) others.push_back(pts[i]);

    Point2f tl,br;
    if (others[0].y < others[1].y){tl=others[0];br=others[1];}
    else                           {tl=others[1];br=others[0];}

    log<<"TL=("<<tl.x<<","<<tl.y<<") BL=("<<bl.x<<","<<bl.y
       <<") BR=("<<br.x<<","<<br.y<<")\n"; log.flush();
    return {tl,bl,br};
}

Mat warpToCanonical(const Mat& img, const vector<Point2f>& markers,
                    int cellPx, ofstream& log) {
    float s=(float)cellPx; int sz=47*cellPx;
    vector<Point2f> src={markers[0],  markers[1],  markers[2] };
    vector<Point2f> dst={{3*s,3*s},   {3*s,44*s},  {44*s,44*s}};
    Mat M=getAffineTransform(src,dst);
    Mat warped;
    warpAffine(img,warped,M,Size(sz,sz),INTER_LINEAR,BORDER_REPLICATE);
    log<<"Warped to "<<sz<<"x"<<sz<<"\n"; log.flush();
    return warped;
}

Mat cropByBoundingBox(const Mat& img, ofstream& log) {
    int minX=img.cols,minY=img.rows,maxX=-1,maxY=-1;
    for (int y=0;y<img.rows;y++)
        for (int x=0;x<img.cols;x++) {
            Vec3b px=img.at<Vec3b>(y,x);
            if (px[0]>120&&px[1]<100&&px[2]<100) continue;
            if (px[0]>200&&px[1]>200&&px[2]>200) continue;
            minX=min(minX,x);minY=min(minY,y);
            maxX=max(maxX,x);maxY=max(maxY,y);
        }
    if (maxX<minX||maxY<minY) throw runtime_error("Bounding box failed.");
    log<<"BBox: "<<minX<<","<<minY<<" "
       <<(maxX-minX+1)<<"x"<<(maxY-minY+1)<<"\n"; log.flush();
    return img(Rect(minX,minY,maxX-minX+1,maxY-minY+1)).clone();
}

string decodeGrid(const Mat& canonical, ofstream& log) {
    const int GRID=47;
    double cW=(double)canonical.cols/GRID;
    double cH=(double)canonical.rows/GRID;
    log<<"decodeGrid: cellW="<<cW<<" cellH="<<cH<<"\n"; log.flush();

    vector<int> symbols;
    for (int row=0;row<GRID;row++)
        for (int col=0;col<GRID;col++) {
            if (isMissingBlockCell(row,col)) continue;
            if (row==GRID-1&&col==GRID-1) continue;
            Point2d centre((col+0.5)*cW,(row+0.5)*cH);
            symbols.push_back(classifyColor(averagePatch(canonical,centre,1)));
        }

    log<<"Symbols: "<<symbols.size()<<"\n"; log.flush();
    string result;
    for (size_t i=0;i+1<symbols.size();i+=2) {
        int code=(symbols[i]<<3)|symbols[i+1];
        if (code<0||code>63) throw runtime_error("Invalid 6-bit value.");
        result.push_back(encodingarray[code]);
    }
    return result;
}

int main(int argc, char** argv) {
    ofstream log("debug_log.txt");
    log<<"HELLO FROM MAIN\n"; log.flush();

    if (argc!=2){cerr<<"Usage: read_barcode <image_path>\n";return 1;}

    string inputPath=argv[1];
    log<<"Input: "<<inputPath<<"\n"; log.flush();

    Mat img=imread(inputPath,IMREAD_COLOR);
    if (img.empty()){
        cerr<<"Failed to load: "<<inputPath<<"\n";
        log<<"Failed to load.\n"; log.flush();
        return 1;
    }
    log<<"Size: "<<img.cols<<"x"<<img.rows<<"\n"; log.flush();

    string debugPath;
    size_t dot=inputPath.rfind('.');
    debugPath=(dot!=string::npos?inputPath.substr(0,dot):inputPath)+"_debug.png";

    try {
        Mat canonical;
        vector<Point2f> markers=findMarkersByContour(img,log);
        log<<"Markers found: "<<markers.size()<<"\n"; log.flush();

        if (markers.size()==3)
            canonical=warpToCanonical(img,markers,20,log);
        else {
            log<<"Using bounding-box fallback.\n"; log.flush();
            canonical=cropByBoundingBox(img,log);
        }

        log<<"Canonical: "<<canonical.cols<<"x"<<canonical.rows<<"\n"; log.flush();

        // Debugging image with grid overlay
        Mat dbg=canonical.clone();
        const int GRID=47;
        double cW=(double)canonical.cols/GRID,cH=(double)canonical.rows/GRID;
        for (int i=0;i<=GRID;i++){
            line(dbg,Point((int)(i*cW),0),Point((int)(i*cW),dbg.rows-1),Scalar(128,128,128),1);
            line(dbg,Point(0,(int)(i*cH)),Point(dbg.cols-1,(int)(i*cH)),Scalar(128,128,128),1);
        }
        imwrite(debugPath,dbg);
        log<<"Debug image: "<<debugPath<<"\n"; log.flush();

        string decoded=decodeGrid(canonical,log);
        log<<"Decoded: ["<<decoded<<"]\n"; log.flush();

        cout<<decoded<<endl;

    } catch(const exception& e){
        log<<"Error: "<<e.what()<<"\n"; log.flush();
        cerr<<"Error: "<<e.what()<<"\n";
        return 1;
    }
    return 0;
}