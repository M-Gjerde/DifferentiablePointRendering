#pragma once
#include "DatasetLibrary.h"
#include "NativeFileDialog.h"

namespace viewer {
    class DatasetBrowser {
        NativeFileDialog dialog;
    public:
        [[nodiscard]] bool active() const { return dialog.active(); }

        void open(const std::filesystem::path& folder) {
            dialog.open(folder, "Choose dataset folder");
        }

        std::optional<std::filesystem::path> poll() {
            const auto folder = dialog.poll();
            if (folder && folder->string().size() >= 2048)
                throw std::runtime_error("Dataset folder path is too long");
            if (folder && !isDatasetDirectory(*folder))
                throw std::runtime_error("Dataset needs images/, scene.xml and points.ply");
            return folder;
        }
    };
}
