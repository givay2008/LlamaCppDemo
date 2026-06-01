#include "EmbeddingManager.h"
#include "llama.h"
#include <iostream>
#include <algorithm>
#include <cctype>
#include <cstring>

namespace LlamaCppDemo 
{
EmbeddingManager::EmbeddingManager() : model_(nullptr), context_(nullptr), initialized_(false), dimension_(0) 
{
}

EmbeddingManager::~EmbeddingManager() 
{
    if (context_) 
    {
        llama_free(context_);
        context_ = nullptr;
    }
    if (model_) 
    {
        llama_model_free(model_);
        model_ = nullptr;
    }
    llama_backend_free();
}

bool EmbeddingManager::Initialize(const std::string& modelPath, int contextSize) 
{
    if (initialized_) 
    {
        return true;
    }

    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;

    model_ = llama_model_load_from_file(modelPath.c_str(), model_params);
    if (!model_) 
    {
        return false;
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = contextSize;
    ctx_params.n_batch = contextSize;
    ctx_params.embeddings = true; 
    ctx_params.n_threads = 4;
    ctx_params.pooling_type = LLAMA_POOLING_TYPE_MEAN;

    context_ = llama_init_from_model(model_, ctx_params);
    if (!context_) 
    {
        std::cerr << "EmbeddingManager: 创建上下文失败" << std::endl;
        llama_model_free(model_);
        model_ = nullptr;
        return false;
    }

    dimension_ = llama_model_n_embd(model_);

    size_t lastSlash = modelPath.find_last_of("/\\");
    modelName_ = (lastSlash != std::string::npos) ? modelPath.substr(lastSlash + 1) : modelPath;

    initialized_ = true;
    std::cout << "EmbeddingManager: 初始化成功，向量维度: " << dimension_ << std::endl;
    return true;
}

std::string EmbeddingManager::PreprocessText(const std::string& text) 
{
    std::string result = text;

    size_t start = result.find_first_not_of(" \t\n\r");
    size_t end = result.find_last_not_of(" \t\n\r");

    if (start == std::string::npos) 
    {
        return "";
    }

    result = result.substr(start, end - start + 1);

    // 增加限制，因为中文字符占用多个字节
    if (result.length() > 1500) 
    {
        result = result.substr(0, 1500);
    }

    return result;
}

std::vector<float> EmbeddingManager::TextToEmbedding(const std::string& text) 
{
    std::vector<float> result;

    if (!initialized_) 
    {
        std::cerr << "EmbeddingManager: 未初始化" << std::endl;
        return result;
    }

    if (text.empty()) 
    {
        std::cerr << "EmbeddingManager: 输入文本为空" << std::endl;
        return result;
    }

    std::string processedText = PreprocessText(text);
    if (processedText.empty()) 
    {
        std::cerr << "EmbeddingManager: 预处理后文本为空" << std::endl;
        return result;
    }

    std::vector<llama_token> tokens;
    tokens.resize(processedText.length() * 4 + 16); // 为中文预留更多空间（UTF-8 中文通常 3 字节）

    const llama_vocab* vocab = llama_model_get_vocab(model_);
    int n_tokens = llama_tokenize(vocab, processedText.c_str(), static_cast<int32_t>(processedText.length()),
        tokens.data(), static_cast<int32_t>(tokens.size()), true, false);

    if (n_tokens < 0) 
    {
        tokens.resize(-n_tokens);
        n_tokens = llama_tokenize(vocab, processedText.c_str(), static_cast<int32_t>(processedText.length()), 
            tokens.data(), static_cast<int32_t>(tokens.size()), true, false);
    }

    if (n_tokens <= 0) 
    {
        std::cerr << "EmbeddingManager: Tokenization 失败，返回 token 数: " << n_tokens << std::endl;
        return result;
    }

    tokens.resize(n_tokens);

    // 清除之前的 KV cache
    llama_memory_t mem = llama_get_memory(context_);
    llama_memory_clear(mem, false);

    llama_batch batch = llama_batch_get_one(tokens.data(), static_cast<int32_t>(tokens.size()));

    // 编码（embedding 模式使用 encode 而不是 decode）
    if (llama_encode(context_, batch) != 0)
    {
        std::cerr << "EmbeddingManager: 编码失败" << std::endl;
        return result;
    }

    float* embeddings = nullptr;

    embeddings = llama_get_embeddings_seq(context_, 0);

    if (!embeddings) 
    {
        std::cout << "EmbeddingManager: 方法 1 失败，尝试方法 2: llama_get_embeddings(context)" << std::endl;
        embeddings = llama_get_embeddings(context_);
    }

    if (!embeddings) 
    {
        std::cout << "EmbeddingManager: 方法 2 失败，尝试方法 3: llama_get_embeddings_ith(context, -1)" << std::endl;
        embeddings = llama_get_embeddings_ith(context_, -1);
    }

    if (!embeddings) 
    {
        std::cerr << "EmbeddingManager: 获取 embeddings 失败（所有方法都失败）" << std::endl;
        return result;
    }

    // 复制结果
    result.assign(embeddings, embeddings + dimension_);

    // 检查是否全为 0
    bool allZero = true;
    float sum = 0.0f;
    for (int i = 0; i < std::min(10, (int)result.size()); i++) 
    {
        sum += std::abs(result[i]);
        if (result[i] != 0.0f) 
        {
            allZero = false;
        }
    }

    if (allZero || sum < 1e-6f) 
    {
        std::cerr << "EmbeddingManager: 生成的 embedding 全为 0 或接近 0！" << std::endl;
        return result;
    }

    for (int i = 0; i < std::min(5, (int)result.size()); i++) 
    {
        std::cout << result[i];
        if (i < 4) std::cout << ", ";
    }

    float norm = 0.0f;
    for (float val : result) 
    {
        norm += val * val;
    }
    norm = std::sqrt(norm);

    if (norm > 0.0f) 
    {
        for (float& val : result) 
        {
            val /= norm;
        }
    }
    else 
    {
        std::cerr << "EmbeddingManager: 向量模长为 0，无法归一化" << std::endl;
    }

    return result;
}

std::vector<std::vector<float>> EmbeddingManager::BatchEmbed(const std::vector<std::string>& texts)
{
    std::vector<std::vector<float>> results;
    results.reserve(texts.size());

    for (const auto& text : texts) 
    {
        results.push_back(TextToEmbedding(text));
    }

    return results;
}

} // namespace LlamaCppDemo
