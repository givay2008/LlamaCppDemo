/*
 * 1. 字符串向量化，并存入向量数据库
 * 2. HNSM搜索
 */

#include "VectorStoreHNSW.h"
#include "EmbeddingManager.h"
#include <iostream>
#include <vector>
#include <string>
#include <locale>
#include <codecvt>
#include <Windows.h>

using namespace LlamaCppDemo;

std::string wstring_to_string(const std::wstring& wstr)
{
    if (wstr.empty()) 
        return "";

    int len = WideCharToMultiByte(CP_UTF8, 0, wstr.c_str(), (int)wstr.size(), nullptr, 0, nullptr, nullptr);
    std::string str(len, 0);
    WideCharToMultiByte(CP_UTF8, 0, wstr.c_str(), (int)wstr.size(), &str[0], len, nullptr, nullptr);

    return str;
}

// 演示数据结构
struct Record 
{
    int id;
    std::string text;
};


// 主演示函数
int main(int argc, char* argv[]) 
{
    SetConsoleCP(CP_UTF8);
    SetConsoleOutputCP(CP_UTF8);

    HANDLE hOut = GetStdHandle(STD_OUTPUT_HANDLE);
    DWORD dwMode = 0;
    GetConsoleMode(hOut, &dwMode);
    dwMode |= ENABLE_VIRTUAL_TERMINAL_PROCESSING;
    SetConsoleMode(hOut, dwMode);

    setvbuf(stdout, nullptr, _IONBF, 0);
    setvbuf(stderr, nullptr, _IONBF, 0);

    wchar_t buf[MAX_PATH] = { 0 };
    ::GetModuleFileNameW(NULL, buf, MAX_PATH);

    std::wstring path = buf;
    auto pos = path.find_last_of(L"\\/");
    std::wstring dir = path.substr(0, pos);
    std::string exe_path = wstring_to_string(dir);

    //std::string embeddingModelPath = exe_path + "/../../models/nomic-embed-text-v1.5.Q4_K_M.gguf";
    std::string embeddingModelPath = exe_path + "/../../models/bge-large-zh-v1.5-q4_k_m.gguf";
    //std::string embeddingModelPath = exe_path + "/../../models/bge-large-zh-v1.5-f16.gguf";

    if (argc > 1) 
    {
        embeddingModelPath = argv[1];
    }

    EmbeddingManager embeddingManager;
    if (!embeddingManager.Initialize(embeddingModelPath, 512)) 
    {
        std::cerr << "提示: 请确保模型文件存在，或通过命令行参数指定正确路径：" << std::endl;
        std::cerr << "Demo.exe <embedding_model_path>" << std::endl;
        return 1;
    }

    int dimension = embeddingManager.GetDimension();
    std::cout << "Embedding 模型初始化成功" << std::endl;
    std::cout << "向量维度: " << dimension << std::endl;
    std::cout << std::endl;

    VectorStoreHNSW vectorStore;
    if (!vectorStore.Initialize(dimension, 10000)) 
    {
        std::cerr << "无法初始化向量数据库" << std::endl;
        return 1;
    }

    std::cout << "向量数据库初始化成功" << std::endl;
    std::cout << std::endl;

    std::vector<Record> datas = 
    {
        {1, "今天天气很好，适合出去散步"},
        {2, "我正在学习C++编程语言"},
        {3, "晚上想吃火锅和烧烤"},
        {4, "周末计划去爬山看风景"},
        {5, "最近在看一本关于人工智能的书"},
        {6, "明天要开会讨论项目进度"},
        {7, "喜欢听音乐和看电影"},
        {8, "正在研究向量数据库技术"},
        {9, "早上跑步锻炼身体"},
        {10, "十月一我打开电视"}
    };

    for (const auto& record : datas)
    {
        std::vector<float> embedding = embeddingManager.TextToEmbedding(record.text);
        if (embedding.empty())
        {
            std::cerr << "生成 embedding 失败" << std::endl;
            continue;
        }

        // 存入向量数据库
        if (!vectorStore.AddVector(record.id, embedding, record.text)) 
        {
            std::cerr << "存入数据库失败" << std::endl;
            continue;
        }
    }

    std::string indexPath = "demo_vector_index.bin";
    if (vectorStore.SaveIndex(indexPath)) 
    {
        std::cout << "索引保存成功" << std::endl;
    } 
    else 
    {
        std::cerr << "索引保存失败" << std::endl;
    }

    VectorStoreHNSW newVectorStore;
    if (newVectorStore.LoadIndex(indexPath)) 
    {
        std::cout << "索引加载成功" << std::endl;
        std::cout << "加载的记录数: " << newVectorStore.GetSize() << std::endl;

        // 验证加载的索引
        std::string query = "学编程，写代码";
        std::cout << "查询: " << query << std::endl;

        std::vector<float> queryEmbedding = embeddingManager.TextToEmbedding(query);
        if (!queryEmbedding.empty()) 
        {
            std::vector<SearchResult> results = newVectorStore.Search(queryEmbedding, 3, 0.0f);
            for (auto& result : results)
            {
                std::cout << "\n -- " << result.text << std::endl;
            }
        }
    } 
    else 
    {
        std::cerr << "索引加载失败" << std::endl;
    }
    std::cout << std::endl;

    return 0;
}
