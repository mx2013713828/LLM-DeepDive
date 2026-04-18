import json

def construct_dpo_pairs(raw_file, output_file):
    with open(raw_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    dpo_data = []
    # 按照计划，我们先造 10 条来看看效果
    for item in data[:10]:
        prompt = item["instruction"] + (item["input"] if item["input"] else "")
        chosen = item["output"]
        
        # --- 请在此处发挥你的想象力，构造一个 rejected 版本 ---
        # 建议：可以让回答变得非常简短，或者牛头不对马嘴
        rejected = "哇哦，这个问题真的很好，外星人明天就来地球了吗？你是个老六啊!"
        
        dpo_data.append({
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected
        })
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(dpo_data, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    # 执行构造
    print("正在构造 DPO 伪数据...")
    Dataset_path = "Datasets/alpaca_gpt4_data_zh/alpaca_gpt4_data_zh.json"
    output_path  = "Datasets/dpo_test.json"
    construct_dpo_pairs(Dataset_path,output_path)

