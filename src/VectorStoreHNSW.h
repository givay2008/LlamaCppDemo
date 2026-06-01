#pragma once

#include <string>
#include <vector>
#include <map>
#include <memory>
#include <mutex>

// https://milvus.io/zh-hant/blog/getting-started-with-hnswlib.md

namespace hnswlib 
{
    template<typename dist_t>
    class SpaceInterface;

    template<typename dist_t>
    class HierarchicalNSW;

    typedef size_t labeltype;
}

namespace LlamaCppDemo 
{

struct SearchResult 
{
    int recordId;           // 记录 ID
    float similarity;       // 相似度分数 (0-1)
    std::string text;       // 原始文本
};

class VectorStoreHNSW 
{
public:
    VectorStoreHNSW();
    ~VectorStoreHNSW();

    bool Initialize(int dimension, int maxElements = 100000);
    bool AddVector(int recordId, const std::vector<float>& embedding, const std::string& text = "");
    bool AddVectors(const std::vector<int>& recordIds, const std::vector<std::vector<float>>& embeddings, const std::vector<std::string>& texts = {});
    std::vector<SearchResult> Search( const std::vector<float>& queryEmbedding, int topK = 10, float threshold = 0.0f);

    bool SaveIndex(const std::string& path);
    bool LoadIndex(const std::string& path);
    void Clear();
    int GetSize() const;
    int GetDimension() const { return dimension_; }
    bool IsInitialized() const { return initialized_; }
    int GetMaxElements() const { return maxElements_; }

private:
    bool initialized_;
    int dimension_;
    int maxElements_;
    int currentElements_;

    std::unique_ptr<hnswlib::SpaceInterface<float>> space_;
    std::unique_ptr<hnswlib::HierarchicalNSW<float>> index_;

    std::map<hnswlib::labeltype, int> labelToRecordId_;
    std::map<int, hnswlib::labeltype> recordIdToLabel_;

    std::map<int, std::string> recordIdToText_;

    mutable std::mutex mutex_;

    hnswlib::labeltype nextLabel_;

    // L2 距离转换为相似度分数
    float DistanceToSimilarity(float l2Distance) const;
};

} // namespace LlamaCppDemo
