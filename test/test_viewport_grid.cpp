#include "tools/realtime_viewer/ViewportGrid.h"
#include <glm/ext/matrix_transform.hpp>
#include <cassert>
#include <iostream>

struct Camera {
    glm::vec3 target{0}, eye{4, -6, 4};
    float distance = 8, fovyDegrees = 45, nearClip = .01f;
    glm::mat4 viewMatrix() const { return glm::lookAt(eye, target, glm::vec3(0, 0, 1)); }
};
struct Bounds { float radius = 2; };

int main() {
    Camera camera; Bounds bounds;
    glm::vec4 color(.12f, .15f, .18f, 1);
    viewer::ViewportBackgroundCache cache;
    constexpr uint32_t width = 320, height = 180;
    const auto plain = cache.get(camera, bounds, width, height, false, color);
    for (std::size_t i = 0; i < plain.size(); i += 4) {
        assert(plain[i] == viewer::channelToByte(color.x));
        assert(plain[i+1] == viewer::channelToByte(color.y));
        assert(plain[i+2] == viewer::channelToByte(color.z));
        assert(plain[i+3] == 255);
    }
    const auto grid = cache.get(camera, bounds, width, height, true, color);
    assert(grid != plain);
    assert(grid == cache.get(camera, bounds, width, height, true, color));
    // Independently project ground-axis points with square-pixel pinhole optics.
    // The old grid's extra aspect factor visibly misaligned non-square views.
    for (auto extent : {glm::uvec2(1171,584),glm::uvec2(500,900),glm::uvec2(600,600)}) {
        const auto pixels=cache.get(camera,bounds,extent.x,extent.y,true,color);
        const auto project=[&](glm::vec3 point) {
            const glm::vec4 p=camera.viewMatrix()*glm::vec4(point,1);
            const float f=.5f*extent.y/std::tan(.5f*glm::radians(camera.fovyDegrees));
            return glm::ivec2(std::lround(.5f*extent.x+f*p.x/-p.z),std::lround(.5f*extent.y-f*p.y/-p.z));
        };
        for (bool xAxis : {true,false}) {
            const auto point=project(xAxis?glm::vec3(2,0,0):glm::vec3(0,2,0));
            assert(point.x>=0&&point.x<static_cast<int>(extent.x)&&point.y>=0&&point.y<static_cast<int>(extent.y));
            const auto offset=(point.y*extent.x+point.x)*4u;
            if(xAxis)assert(pixels[offset]>pixels[offset+1]+20);
            else assert(pixels[offset+1]>pixels[offset]+20);
        }
        auto projection=viewer::orbitGridProjection(camera,extent.x,extent.y);
        projection.cx+=70; projection.fx*=1.2f;
        const auto offset=cache.get(camera,bounds,extent.x,extent.y,true,color,projection);
        assert(offset!=pixels);
        viewer::ViewportBackgroundCache fresh;
        assert(offset==fresh.get(camera,bounds,extent.x,extent.y,true,color,projection));
    }
    const auto projectPixel=[](const Camera& view,glm::vec3 point) {
        const auto local=view.viewMatrix()*glm::vec4(point,1);
        const float f=180.f/std::tan(.5f*glm::radians(view.fovyDegrees));
        return glm::vec2(320.f+f*local.x/-local.z,180.f-f*local.y/-local.z);
    };
    const glm::vec4 neutral(.14f,.14f,.14f,1);
    // Integrate visible axis contrast across its projected normal. At grazing
    // angles the old depth-only footprint shrank these axes below one pixel.
    for(const auto eye:{glm::vec3(4,-6,4),glm::vec3(4,-6,.75f),glm::vec3(6,-4,1.5f)}) {
        Camera view;view.eye=eye;view.distance=glm::length(eye);
        const auto pixels=cache.get(view,bounds,640,360,true,neutral);
        for(bool red:{true,false}) {
            const auto point=red?glm::vec3(2,0,0):glm::vec3(0,2,0);
            const auto center=projectPixel(view,point);
            const auto tangent=projectPixel(view,point+(red?glm::vec3(1,0,0):glm::vec3(0,1,0)))-center;
            const auto normal=glm::normalize(glm::vec2(-tangent.y,tangent.x));
            const auto contrast=[&](glm::vec2 p) {
                const int x=static_cast<int>(std::floor(p.x)),y=static_cast<int>(std::floor(p.y));
                assert(x>=0&&x+1<640&&y>=0&&y+1<360);
                const auto sample=[&](int px,int py) {
                    const auto i=(py*640+px)*4;
                    return static_cast<float>(red?pixels[i]-pixels[i+1]:pixels[i+1]-pixels[i]);
                };
                return std::max(0.f,glm::mix(glm::mix(sample(x,y),sample(x+1,y),p.x-x),
                    glm::mix(sample(x,y+1),sample(x+1,y+1),p.x-x),p.y-y));
            };
            float area=0;
            for(int i=-24;i<=24;++i)area+=.25f*contrast(center+normal*(i*.25f));
            const float fullContrast=.82f*(red?.46f:.27f)*255.f;
            if(area/fullContrast<=2.4f||area/fullContrast>=3.6f)
                std::cerr<<"Axis width: "<<area/fullContrast<<" red="<<red<<" eye="<<eye.x<<","<<eye.y<<","<<eye.z<<'\n';
            assert(area/fullContrast>2.4f&&area/fullContrast<3.6f);
        }
    }
    // A near axis remains visible, an intermediate one fades, and a far row
    // returns completely to the background instead of accumulating grid noise.
    Camera lowView;lowView.eye={0,-6,1.5f};lowView.distance=glm::length(lowView.eye);
    const auto faded=cache.get(lowView,bounds,640,360,true,neutral);
    const auto greenContrast=[&](float y) {
        const auto point=projectPixel(lowView,{0,y,0});
        const int x=std::lround(point.x),row=std::lround(point.y);
        assert(x>=0&&x<640&&row>=0&&row<360);
        const auto i=(row*640+x)*4;
        return static_cast<int>(faded[i+1])-faded[i];
    };
    assert(greenContrast(2)>40);
    assert(greenContrast(20)>0&&greenContrast(20)<greenContrast(2)/2);
    const int farRow=std::lround(projectPixel(lowView,{0,120,0}).y);
    for(int x=0;x<640;++x)for(int c=0;c<3;++c)
        assert(faded[(farRow*640+x)*4+c]==viewer::channelToByte(neutral[c]));
    // A fresh cache is a useful oracle for every independently changed key field.
    auto verify = [&](uint32_t w = width, uint32_t h = height, bool enabled = true) {
        viewer::ViewportBackgroundCache fresh;
        assert(cache.get(camera, bounds, w, h, enabled, color) == fresh.get(camera, bounds, w, h, enabled, color));
    };
    camera.eye.x += 1; verify();
    camera.target.y += .2f; verify();
    camera.fovyDegrees = 60; verify();
    camera.nearClip = 5; verify();
    camera.nearClip = .01f; verify();
    camera.distance = 50; verify();
    bounds.radius = 50; verify();
    color.x = .7f; verify();
    verify(180, 320); verify(800, 600); verify(width, height, false);
    // Looking away from the ground must leave only the flat background.
    camera.eye = {0, 0, 4}; camera.target = {1, 0, 6};
    const auto sky = cache.get(camera, bounds, width, height, true, color);
    assert(sky == cache.get(camera, bounds, width, height, false, color));
    std::cout << "Viewport grid and cache regressions passed\n";
}
