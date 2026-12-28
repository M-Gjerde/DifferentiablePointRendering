// =====================================
// File: Pale.Assets.AssimpMeshLoader.ixx
// =====================================
module;

#include <assimp/Importer.hpp>
#include <assimp/scene.h>
#include <assimp/postprocess.h>
#include <cctype>

export module Pale.Assets:AssimpMeshLoader;

import Pale.Assets.Core;
import :Mesh;
import Pale.Log;

export namespace Pale {
    struct AssimpMeshLoader : IAssetLoader<Mesh> {
        AssetPtr<Mesh> load(const AssetHandle & /*id*/, const AssetMeta &meta) override {
            Assimp::Importer importer;
            auto extension = meta.path.extension().string();
            for (char& c : extension) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            // Assimp's smooth-normal pass assumes separate face corners. Indexed
            // PLYs can share a vertex across sharp edges, overwriting its normal
            // with that of the last incident face. Keep authored normals as-is.
            const auto normals = extension == ".ply" ? 0u : unsigned(aiProcess_GenSmoothNormals);
            const aiScene *scene = importer.ReadFile(
                meta.path.string(),
                normals |
                aiProcess_CalcTangentSpace |
                aiProcess_Triangulate |
                aiProcess_ImproveCacheLocality |
                aiProcess_SortByPType
            );


            if (!scene || !scene->HasMeshes()) return {};


            auto mesh = std::make_shared<Mesh>();
            mesh->submeshes.reserve(scene->mNumMeshes);
            mesh->name = meta.path.filename().replace_extension("");

            for (unsigned m = 0; m < scene->mNumMeshes; ++m) {
                const aiMesh *am = scene->mMeshes[m];
                Submesh sm{};
                sm.positions.reserve(am->mNumVertices);
                sm.normals.reserve(am->mNumVertices);
                if (am->HasTextureCoords(0)) sm.uvs.reserve(am->mNumVertices);


                for (unsigned v = 0; v < am->mNumVertices; ++v) {
                    auto P = am->mVertices[v];
                    sm.positions.push_back({P.x, P.y, P.z});
                    if (am->HasNormals()) {
                        auto N = am->mNormals[v];
                        sm.normals.push_back({N.x, N.y, N.z});
                    } else {
                        // meshVertexNormal falls back to the hit triangle's normal.
                        sm.normals.push_back({0.f, 0.f, 0.f});
                    }
                    if (am->HasTextureCoords(0)) {
                        auto T = am->mTextureCoords[0][v];
                        sm.uvs.push_back({T.x, T.y});
                    }
                }


                unsigned int nonTriangleFaceCount = 0;
                for (unsigned f = 0; f < am->mNumFaces; ++f) {
                    const aiFace &face = am->mFaces[f];
                    if (face.mNumIndices != 3) {
                        nonTriangleFaceCount++;
                        continue;
                    }

                    if (face.mNumIndices == 3) {
                        sm.indices.push_back(face.mIndices[0]);
                        sm.indices.push_back(face.mIndices[1]);
                        sm.indices.push_back(face.mIndices[2]);
                    }
                }

                if (nonTriangleFaceCount != 0) {
                    Log::PA_WARN("NonTriangleFaceCount nonZero: {}, Meshes might not render correctly", nonTriangleFaceCount);
                }
                sm.materialIndex = static_cast<int>(am->mMaterialIndex);
                mesh->submeshes.emplace_back(std::move(sm));
            }
            return mesh;
        }
    };
}
