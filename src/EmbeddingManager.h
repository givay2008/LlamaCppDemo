#pragma once

#include <string>
#include <vector>
#include <memory>

struct llama_model;
struct llama_context;

namespace LlamaCppDemo 
{

class EmbeddingManager 
{
public:
    EmbeddingManager();
    ~EmbeddingManager();

    bool Initialize(const std::string& modelPath, int contextSize = 512);
    std::vector<float> TextToEmbedding(const std::string& text);
    std::vector<std::vector<float>> BatchEmbed(const std::vector<std::string>& texts);
    int GetDimension() const { return dimension_; }
    bool IsInitialized() const { return initialized_; }
    std::string GetModelName() const { return modelName_; }

private:
    llama_model* model_;
    llama_context* context_;
    bool initialized_;
    int dimension_;
    std::string modelName_;
    std::string PreprocessText(const std::string& text);
};
}
