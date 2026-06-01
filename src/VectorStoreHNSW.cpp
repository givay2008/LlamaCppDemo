#include "VectorStoreHNSW.h"
#include "hnswlib/hnswlib.h"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <cmath>

namespace LlamaCppDemo 
{

VectorStoreHNSW::VectorStoreHNSW() : initialized_(false), dimension_(0), maxElements_(0), currentElements_(0), nextLabel_(0) 
{
}

VectorStoreHNSW::~VectorStoreHNSW() 
{
    Clear();
}

bool VectorStoreHNSW::Initialize(int dimension, int maxElements) 
{
    std::lock_guard<std::mutex> lock(mutex_);

    if (dimension <= 0 || maxElements <= 0) 
    {
        std::cerr << "VectorStoreHNSW: 无效的参数: dimension=" << dimension  << ", maxElements=" << maxElements << std::endl;
        return false;
    }

    dimension_ = dimension;
    maxElements_ = maxElements;
    currentElements_ = 0;
    nextLabel_ = 0;

    space_ = std::make_unique<hnswlib::L2Space>(dimension_);
    index_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(space_.get(), maxElements_, 16, 200);
    index_->setEf(50);

    initialized_ = true;
    std::cout << "VectorStoreHNSW: 初始化成功，维度: " << dimension_  << ", 最大容量: " << maxElements_ << std::endl;
    return true;
}

bool VectorStoreHNSW::AddVector(int recordId, const std::vector<float>& embedding, const std::string& text) 
{
    std::lock_guard<std::mutex> lock(mutex_);

    if (!initialized_)
    {
        std::cerr << "VectorStoreHNSW 未初始化" << std::endl;
        return false;
    }

    if (embedding.size() != static_cast<size_t>(dimension_)) 
    {
        std::cerr << "VectorStoreHNSW 向量维度不匹配: " << embedding.size() << " vs " << dimension_ << std::endl;
        return false;
    }

    if (currentElements_ >= maxElements_) 
    {
        std::cerr << "VectorStoreHNSW 索引已满，无法添加更多向量" << std::endl;
        return false;
    }

    if (recordIdToLabel_.find(recordId) != recordIdToLabel_.end()) 
    {
        std::cerr << "VectorStoreHNSW recordId " << recordId << " 已存在" << std::endl;
        return false;
    }

    hnswlib::labeltype label = nextLabel_++;

    try 
    {
        index_->addPoint(embedding.data(), label);
    } 
    catch (const std::exception& e) 
    {
        std::cerr << "VectorStoreHNSW 添加向量失败: " << e.what() << std::endl;
        return false;
    }

    labelToRecordId_[label] = recordId;
    recordIdToLabel_[recordId] = label;

    if (!text.empty()) 
    {
        recordIdToText_[recordId] = text;
    }

    currentElements_++;
    return true;
}

bool VectorStoreHNSW::AddVectors( const std::vector<int>& recordIds,  const std::vector<std::vector<float>>& embeddings,  const std::vector<std::string>& texts) 
{
    if (recordIds.size() != embeddings.size()) 
    {
        std::cerr << "VectorStoreHNSW recordIds 和 embeddings 数量不匹配" << std::endl;
        return false;
    }

    if (!texts.empty() && texts.size() != recordIds.size()) 
    {
        std::cerr << "VectorStoreHNSW texts 数量不匹配" << std::endl;
        return false;
    }

    for (size_t i = 0; i < recordIds.size(); ++i)
    {
        std::string text = texts.empty() ? "" : texts[i];
        if (!AddVector(recordIds[i], embeddings[i], text)) 
        {
            return false;
        }
    }

    return true;
}

std::vector<SearchResult> VectorStoreHNSW::Search(const std::vector<float>& queryEmbedding, int topK, float threshold)
{
    std::lock_guard<std::mutex> lock(mutex_);

    std::vector<SearchResult> results;

    if (!initialized_)
    {
        std::cerr << "VectorStoreHNSW 未初始化" << std::endl;
        return results;
    }

    if (queryEmbedding.size() != static_cast<size_t>(dimension_))
    {
        std::cerr << "VectorStoreHNSW 查询向量维度不匹配" << std::endl;
        return results;
    }

    if (currentElements_ == 0)
    {
        std::cout << "VectorStoreHNSW 向量存储为空" << std::endl;
        return results;
    }

    int actualTopK = std::min(topK, currentElements_);
    std::priority_queue<std::pair<float, hnswlib::labeltype>> searchResults;
    try 
    {
        searchResults = index_->searchKnn(queryEmbedding.data(), actualTopK);
    } 
    catch (const std::exception& e) 
    {
        std::cerr << "VectorStoreHNSW 搜索失败: " << e.what() << std::endl;
        return results;
    }

    std::vector<SearchResult> tempResults;
    while (!searchResults.empty())
    {
        auto [distance, label] = searchResults.top();
        searchResults.pop();

        float similarity = DistanceToSimilarity(distance);

        if (similarity < threshold)
        {
            continue;
        }

        // 查找 recordId
        auto it = labelToRecordId_.find(label);
        if (it == labelToRecordId_.end())
        {
            continue;
        }

        SearchResult result;
        result.recordId = it->second;
        result.similarity = similarity;

        auto textIt = recordIdToText_.find(result.recordId);
        if (textIt != recordIdToText_.end()) 
        {
            result.text = textIt->second;
        }

        tempResults.push_back(result);
    }

    std::reverse(tempResults.begin(), tempResults.end());
    results = std::move(tempResults);

    std::cout << "VectorStoreHNSW 搜索完成，找到 " << results.size() << " 个结果" << std::endl;
    return results;
}

bool VectorStoreHNSW::SaveIndex(const std::string& path) 
{
    std::lock_guard<std::mutex> lock(mutex_);

    if (!initialized_) 
    {
        std::cerr << "VectorStoreHNSW 未初始化" << std::endl;
        return false;
    }

    try
    {
        index_->saveIndex(path);

        std::string metaPath = path + ".meta";
        std::ofstream metaFile(metaPath, std::ios::binary);
        if (!metaFile.is_open()) 
        {
            std::cerr << "VectorStoreHNSW 无法创建元数据文件: " << metaPath << std::endl;
            return false;
        }

        metaFile.write(reinterpret_cast<const char*>(&dimension_), sizeof(dimension_));
        metaFile.write(reinterpret_cast<const char*>(&maxElements_), sizeof(maxElements_));
        metaFile.write(reinterpret_cast<const char*>(&currentElements_), sizeof(currentElements_));
        metaFile.write(reinterpret_cast<const char*>(&nextLabel_), sizeof(nextLabel_));

        size_t mapSize = labelToRecordId_.size();
        metaFile.write(reinterpret_cast<const char*>(&mapSize), sizeof(mapSize));
        for (const auto& [label, recordId] : labelToRecordId_) 
        {
            metaFile.write(reinterpret_cast<const char*>(&label), sizeof(label));
            metaFile.write(reinterpret_cast<const char*>(&recordId), sizeof(recordId));
        }

        size_t textSize = recordIdToText_.size();
        metaFile.write(reinterpret_cast<const char*>(&textSize), sizeof(textSize));
        for (const auto& [recordId, text] : recordIdToText_) 
        {
            metaFile.write(reinterpret_cast<const char*>(&recordId), sizeof(recordId));
            size_t textLen = text.length();
            metaFile.write(reinterpret_cast<const char*>(&textLen), sizeof(textLen));
            metaFile.write(text.data(), textLen);
        }

        metaFile.close();
        std::cout << "VectorStoreHNSW 索引已保存到: " << path << std::endl;
        return true;
    }
    catch (const std::exception& e) 
    {
        std::cerr << "VectorStoreHNSW 保存索引失败: " << e.what() << std::endl;
        return false;
    }
}

bool VectorStoreHNSW::LoadIndex(const std::string& path) 
{
    std::lock_guard<std::mutex> lock(mutex_);

    try 
    {
        std::string metaPath = path + ".meta";
        std::ifstream metaFile(metaPath, std::ios::binary);
        if (!metaFile.is_open()) 
        {
            std::cerr << "VectorStoreHNSW 无法打开元数据文件: " << metaPath << std::endl;
            return false;
        }

        int dimension, maxElements, currentElements;
        hnswlib::labeltype nextLabel;
        metaFile.read(reinterpret_cast<char*>(&dimension), sizeof(dimension));
        metaFile.read(reinterpret_cast<char*>(&maxElements), sizeof(maxElements));
        metaFile.read(reinterpret_cast<char*>(&currentElements), sizeof(currentElements));
        metaFile.read(reinterpret_cast<char*>(&nextLabel), sizeof(nextLabel));

        if (!initialized_) 
        {
            dimension_ = dimension;
            maxElements_ = maxElements;
            space_ = std::make_unique<hnswlib::L2Space>(dimension_);
        }
        else if (dimension != dimension_) 
        {
            std::cerr << "VectorStoreHNSW 维度不匹配: " << dimension << " vs " << dimension_ << std::endl;
            metaFile.close();
            return false;
        }

        index_ = std::make_unique<hnswlib::HierarchicalNSW<float>>(space_.get(), path, false, maxElements);
        index_->setEf(50);

        size_t mapSize;
        metaFile.read(reinterpret_cast<char*>(&mapSize), sizeof(mapSize));
        labelToRecordId_.clear();
        recordIdToLabel_.clear();
        for (size_t i = 0; i < mapSize; ++i) 
        {
            hnswlib::labeltype label;
            int recordId;
            metaFile.read(reinterpret_cast<char*>(&label), sizeof(label));
            metaFile.read(reinterpret_cast<char*>(&recordId), sizeof(recordId));
            labelToRecordId_[label] = recordId;
            recordIdToLabel_[recordId] = label;
        }

        size_t textSize;
        metaFile.read(reinterpret_cast<char*>(&textSize), sizeof(textSize));
        recordIdToText_.clear();
        for (size_t i = 0; i < textSize; ++i)
        {
            int recordId;
            size_t textLen;
            metaFile.read(reinterpret_cast<char*>(&recordId), sizeof(recordId));
            metaFile.read(reinterpret_cast<char*>(&textLen), sizeof(textLen));
            std::string text(textLen, '\0');
            metaFile.read(&text[0], textLen);
            recordIdToText_[recordId] = text;
        }

        metaFile.close();

        currentElements_ = currentElements;
        nextLabel_ = nextLabel;
        initialized_ = true;

        std::cout << "VectorStoreHNSW 索引已加载: " << path << " (" << currentElements_ << " 个向量)" << std::endl;
        return true;
    } 
    catch (const std::exception& e)
    {
        std::cerr << "VectorStoreHNSW 加载索引失败: " << e.what() << std::endl;
        return false;
    }
}

void VectorStoreHNSW::Clear()
{
    std::lock_guard<std::mutex> lock(mutex_);

    index_.reset();
    space_.reset();
    labelToRecordId_.clear();
    recordIdToLabel_.clear();
    recordIdToText_.clear();
    currentElements_ = 0;
    nextLabel_ = 0;
    initialized_ = false;
}

int VectorStoreHNSW::GetSize() const 
{
    std::lock_guard<std::mutex> lock(mutex_);
    return currentElements_;
}

float VectorStoreHNSW::DistanceToSimilarity(float l2Distance) const 
{
    return 1.0f / (1.0f + l2Distance);
}

} // namespace LlamaCppDemo
