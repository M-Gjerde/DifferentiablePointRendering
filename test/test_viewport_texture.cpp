#define GL_GLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include "tools/realtime_viewer/ViewportTexture.h"
#include <cassert>
#include <iostream>

namespace {
    GLuint failedTexture = 0;
    void failedImage(GLenum target,GLint level,GLint,GLsizei width,GLsizei height,GLint border,
                     GLenum format,GLenum type,const void* data) {
        GLint bound=0;glGetIntegerv(GL_TEXTURE_BINDING_2D,&bound);failedTexture=static_cast<GLuint>(bound);
        glTexImage2D(target,level,-1,width,height,border,format,type,data);
    }
    void failedUpload(GLenum target,GLint level,GLint x,GLint y,GLsizei width,GLsizei height,
                      GLenum,GLenum type,const void* data) {
        glTexSubImage2D(target,level,x,y,width,height,GL_NONE,type,data);
    }
    void thrownImage(GLenum,GLint,GLint,GLsizei,GLsizei,GLint,GLenum,GLenum,const void*) {
        GLint bound=0;glGetIntegerv(GL_TEXTURE_BINDING_2D,&bound);failedTexture=static_cast<GLuint>(bound);
        throw std::runtime_error("injected upload exception");
    }
    std::vector<std::uint8_t> read(const viewer::Texture2D& texture) {
        glBindTexture(GL_TEXTURE_2D,texture.id);
        std::vector<std::uint8_t> result(texture.width*texture.height*4);
        glGetTexImage(GL_TEXTURE_2D,0,GL_RGBA,GL_UNSIGNED_BYTE,result.data());
        assert(glGetError()==GL_NO_ERROR);return result;
    }
}

int main() {
    const auto platform=reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(eglGetProcAddress("eglGetPlatformDisplayEXT"));
    assert(platform);
    EGLDisplay display=platform(EGL_PLATFORM_SURFACELESS_MESA,EGL_DEFAULT_DISPLAY,nullptr);
    assert(eglInitialize(display,nullptr,nullptr));assert(eglBindAPI(EGL_OPENGL_API));
    const EGLint attributes[]={EGL_SURFACE_TYPE,EGL_PBUFFER_BIT,EGL_RENDERABLE_TYPE,EGL_OPENGL_BIT,EGL_RED_SIZE,8,EGL_GREEN_SIZE,8,EGL_BLUE_SIZE,8,EGL_ALPHA_SIZE,8,EGL_NONE};
    EGLConfig config;EGLint count=0;assert(eglChooseConfig(display,attributes,&config,1,&count)&&count);
    const EGLint extent[]={EGL_WIDTH,32,EGL_HEIGHT,32,EGL_NONE};
    const auto surface=eglCreatePbufferSurface(display,config,extent);
    const auto context=eglCreateContext(display,config,EGL_NO_CONTEXT,nullptr);
    assert(context!=EGL_NO_CONTEXT&&surface!=EGL_NO_SURFACE);
    assert(eglMakeCurrent(display,surface,surface,context));

    viewer::Texture2D texture;
    const std::vector<std::uint8_t> oldPixels(4*4*4,173),newPixels(8*6*4,29);
    texture.update(oldPixels,4,4);const GLuint original=texture.id;
    assert(texture.revision==1);
    assert(read(texture)==oldPixels);
    for(auto upload:{&failedImage,&thrownImage}) {
        bool failed=false;
        try {texture.update(newPixels,8,6,upload);}catch(const std::runtime_error&) {failed=true;}
        assert(failed&&texture.id==original&&texture.width==4&&texture.height==4);
        assert(texture.revision==1);
        assert(!glIsTexture(failedTexture));
        assert(read(texture)==oldPixels);
    }
    bool failed=false;
    try {texture.update(std::vector<std::uint8_t>(oldPixels.size(),0),4,4,&glTexImage2D,&failedUpload);}
    catch(const std::runtime_error&) {failed=true;}
    assert(failed&&texture.id==original&&read(texture)==oldPixels);
    assert(texture.revision==1);
    // A previous unrelated GL error must not poison a valid retry.
    glBindTexture(GL_NONE,0);
    texture.update(newPixels,8,6);
    assert(texture.id!=original&&!glIsTexture(original));
    assert(texture.width==8&&texture.height==6&&read(texture)==newPixels);
    assert(texture.revision==2);
    texture.update(std::vector<std::uint8_t>(newPixels.size(),91),8,6);
    assert(read(texture)==std::vector<std::uint8_t>(newPixels.size(),91));
    assert(texture.revision==3);
    texture.destroy();assert(!texture.id&&!texture.width&&!texture.height);

    eglMakeCurrent(display,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT);
    eglDestroyContext(display,context);eglDestroySurface(display,surface);eglTerminate(display);
    std::cout<<"Failed GL allocations/uploads retain the last preview and a valid retry publishes new pixels\n";
}
