#pragma once

#include "Renderer/GPUDataStructures.h"
#include <filesystem>
#include <iomanip>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <vector>
#include <pugixml.hpp>

namespace viewer {
    // Match the emitter trainer's camera-only scene, even when the source
    // includes reference lights or meshes that would obscure the initial PLY.
    inline pugi::xml_document emitterCameraScene(const std::filesystem::path& source) {
        pugi::xml_document document;
        if (!document.load_file(source.c_str())) throw std::runtime_error("Could not read scene " + source.string());
        auto root = document.child("scene");
        if (!root.child("sensor")) throw std::runtime_error("No camera sensors in " + source.string());
        for (auto node = root.first_child(); node;) {
            const auto next = node.next_sibling();
            if (std::string_view(node.name()) != "sensor") root.remove_child(node);
            node = next;
        }
        return document;
    }

    // Keep an ordinary, reopenable PBdR scene beside the edited PLY. Rebase
    // relative asset paths before moving the original XML into the snapshot.
    inline void writeEditedScene(const std::filesystem::path& source, const std::filesystem::path& assetRoot,
            const std::filesystem::path& destination, const std::vector<Pale::CameraGPU>& additions,
            const std::set<std::string>& removedSensors, const std::set<std::string>& removedShapes) {
        pugi::xml_document document;
        if (!document.load_file(source.c_str())) throw std::runtime_error("Could not read scene " + source.string());
        for (auto item : document.select_nodes("//string[@name='filename']")) {
            auto value = item.node().attribute("value");
            const std::filesystem::path path(value.value());
            if (path.is_absolute()) continue;
            const auto local = source.parent_path()/path;
            value.set_value((std::filesystem::exists(local) ? local : assetRoot/path).lexically_normal().c_str());
        }
        auto root = document.child("scene");
        for (auto node = root.first_child(); node;) {
            const auto next = node.next_sibling();
            const std::string_view type = node.name();
            const auto id = node.attribute("id").value();
            if ((type == "sensor" && removedSensors.contains(id)) ||
                (type == "shape" && removedShapes.contains(id))) root.remove_child(node);
            node = next;
        }
        for (const auto& camera : additions) {
            if (root.find_child_by_attribute("sensor","id",camera.name)) continue;
            auto sensor = root.append_child("sensor");
            sensor.append_attribute("type") = camera.orthographic ? "orthographic" : "perspective";
            sensor.append_attribute("id") = camera.name;
            auto field = [](pugi::xml_node parent, const char* type, const char* name, auto value) {
                auto node=parent.append_child(type);
                node.append_attribute("name") = name;
                node.append_attribute("value").set_value(value);
            };
            const auto& p = camera.proj.row;
            if (camera.orthographic) {
                field(sensor,"float","left",(-1.f-p[0][3])/p[0][0]);
                field(sensor,"float","right",(1.f-p[0][3])/p[0][0]);
                field(sensor,"float","bottom",(-1.f-p[1][3])/p[1][1]);
                field(sensor,"float","top",(1.f-p[1][3])/p[1][1]);
                field(sensor,"float","near_clip",p[2][3]/p[2][2]);
                field(sensor,"float","far_clip",(p[2][3]-1.f)/p[2][2]);
            } else {
                field(sensor,"string","camera_model","pinhole_intrinsics");
                field(sensor,"float","fx",camera.fx); field(sensor,"float","fy",camera.fy);
                field(sensor,"float","cx",camera.cx); field(sensor,"float","cy",camera.cy);
                field(sensor,"float","near_clip",p[2][3]/p[2][2]);
                field(sensor,"float","far_clip",p[2][3]/(1.f+p[2][2]));
            }
            if (camera.primaryNearClip > 0.0f)
                field(sensor,"boolean","clip_primary_rays",true);
            field(sensor,"boolean","adjoint_source",false);
            auto transform=sensor.append_child("transform");
            transform.append_attribute("name") = "to_world";
            auto lookat=transform.append_child("lookat");
            const auto& m=camera.invView.row;
            const glm::vec3 origin{m[0][3],m[1][3],m[2][3]};
            auto vectorAttribute=[&](const char* name,glm::vec3 v) {
                std::ostringstream stream;
                stream << std::setprecision(9) << v.x << ',' << v.y << ',' << v.z;
                lookat.append_attribute(name)=stream.str().c_str();
            };
            vectorAttribute("origin",origin);
            vectorAttribute("target",origin-glm::vec3(m[0][2],m[1][2],m[2][2]));
            vectorAttribute("up",{m[0][1],m[1][1],m[2][1]});
            auto film=sensor.append_child("film");
            film.append_attribute("type")="hdrfilm";
            field(film,"integer","width",camera.width); field(film,"integer","height",camera.height);
            film.append_child("rfilter").append_attribute("type")="box";
        }
        auto temporary=destination;
        temporary += ".tmp";
        if (!document.save_file(temporary.c_str())) throw std::runtime_error("Could not write " + destination.string());
        std::filesystem::rename(temporary,destination);
    }
}
