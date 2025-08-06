import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from PIL import Image
import os
from IPython.display import HTML, display
import numpy as np

def load_json_files(json_paths):
    """加载三个JSON文件"""
    json_data = []
    for path in json_paths:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            json_data.append(data)
    return json_data

def create_comparison_table(base_dir, json_files, output_html='comparison_table.html'):
    """
    创建对比表格
    
    参数:
    base_dir: 基础目录路径
    json_files: 三个JSON文件的路径列表
    output_html: 输出HTML文件名
    """
    
    # 构建完整的JSON文件路径
    json_paths = [os.path.join(base_dir, f) for f in json_files]
    
    # 加载JSON数据
    json_data = load_json_files(json_paths)
    
    # 获取所有图片的信息（以第一个JSON为基准，因为image和Caption字段一致）
    base_data = json_data[0]
    
    # 创建表格数据
    table_data = []
    
    for item in base_data:
        image_path = os.path.join(base_dir, item['image'])
        
        # 检查图片是否存在
        if not os.path.exists(image_path):
            print(f"警告：图片不存在 {image_path}")
            continue
            
        row = {
            'image_path': image_path,
            'image_name': item['image'],
            'caption': item['Caption']
        }
        
        # 为每个JSON文件添加GPTCaption和total_tokens
        for i, data in enumerate(json_data):
            # 找到对应的条目
            matching_item = None
            for json_item in data:
                if json_item['image'] == item['image']:
                    matching_item = json_item
                    break
            
            if matching_item:
                row[f'gpt_caption_{i+1}'] = matching_item['GPTCaption']
                row[f'total_tokens_{i+1}'] = matching_item['total_tokens']
            else:
                row[f'gpt_caption_{i+1}'] = "未找到"
                row[f'total_tokens_{i+1}'] = 0
        
        table_data.append(row)
    
    # 创建DataFrame
    df = pd.DataFrame(table_data)
    
    # 生成HTML表格
    create_html_table(df, output_html)
    
    return df

def create_html_table(df, output_file):
    """创建HTML表格与图片显示"""
    
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="UTF-8">
        <title>图片与GPT描述对比表格</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; }
            table { border-collapse: collapse; width: 100%; margin-top: 20px; }
            th, td { border: 1px solid #ddd; padding: 12px; text-align: left; vertical-align: top; }
            th { background-color: #f2f2f2; font-weight: bold; }
            .image-cell { width: 200px; text-align: center; }
            .image-cell img { max-width: 180px; max-height: 180px; object-fit: contain; }
            .caption-cell { width: 300px; }
            .gpt-cell { width: 400px; }
            .tokens { font-weight: bold; color: #666; margin-top: 10px; }
            tr:nth-child(even) { background-color: #f9f9f9; }
            .header-group { background-color: #e6f3ff; }
        </style>
    </head>
    <body>
        <h1>图片与GPT描述对比表格</h1>
        <table>
            <thead>
                <tr>
                    <th class="image-cell">图片</th>
                    <th class="caption-cell">原始描述 (Caption)</th>
                    <th class="gpt-cell header-group">JSON文件1<br>GPT描述 & Tokens</th>
                    <th class="gpt-cell header-group">JSON文件2<br>GPT描述 & Tokens</th>
                    <th class="gpt-cell header-group">JSON文件3<br>GPT描述 & Tokens</th>
                </tr>
            </thead>
            <tbody>
    """
    
    for index, row in df.iterrows():
        # 检查图片是否存在
        if os.path.exists(row['image_path']):
            img_src = f"file://{os.path.abspath(row['image_path'])}"
            img_tag = f'<img src="{img_src}" alt="{row["image_name"]}" title="{row["image_name"]}">'
        else:
            img_tag = f'<p>图片未找到:<br>{row["image_name"]}</p>'
        
        html_content += f"""
            <tr>
                <td class="image-cell">
                    {img_tag}
                    <br><small>{row['image_name']}</small>
                </td>
                <td class="caption-cell">{row['caption']}</td>
                <td class="gpt-cell">
                    {row['gpt_caption_1']}
                    <div class="tokens">Tokens: {row['total_tokens_1']}</div>
                </td>
                <td class="gpt-cell">
                    {row['gpt_caption_2']}
                    <div class="tokens">Tokens: {row['total_tokens_2']}</div>
                </td>
                <td class="gpt-cell">
                    {row['gpt_caption_3']}
                    <div class="tokens">Tokens: {row['total_tokens_3']}</div>
                </td>
            </tr>
        """
    
    html_content += """
            </tbody>
        </table>
        <script>
            // 添加一些交互功能
            document.addEventListener('DOMContentLoaded', function() {
                // 点击图片放大
                const images = document.querySelectorAll('.image-cell img');
                images.forEach(img => {
                    img.style.cursor = 'pointer';
                    img.addEventListener('click', function() {
                        window.open(this.src, '_blank');
                    });
                });
            });
        </script>
    </body>
    </html>
    """
    
    # 保存HTML文件
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"HTML表格已生成: {output_file}")

def display_summary_stats(df):
    """显示统计摘要"""
    print("\n=== 统计摘要 ===")
    print(f"总图片数量: {len(df)}")
    
    # Token统计
    for i in range(1, 4):
        tokens_col = f'total_tokens_{i}'
        if tokens_col in df.columns:
            avg_tokens = df[tokens_col].mean()
            max_tokens = df[tokens_col].max()
            min_tokens = df[tokens_col].min()
            print(f"JSON文件{i} - 平均tokens: {avg_tokens:.1f}, 最大: {max_tokens}, 最小: {min_tokens}")

# 主函数
def main():
    """
    使用示例:
    修改以下路径为你的实际路径
    """
    
    # 配置路径
    base_directory = "."  # 基础目录
    json_files = [
        "image_metadata_sampled_4o_processed.json",  # 替换为实际的JSON文件名
        "image_metadata_sampled_o4mini_processed.json",  # 替换为实际的JSON文件名
        "image_metadata_sampled_gemini_processed.json"   # 替换为实际的JSON文件名
    ]
    
    try:
        # 创建对比表格
        df = create_comparison_table(base_directory, json_files)
        
        # 显示统计信息
        display_summary_stats(df)
        
        # 也可以保存为Excel文件
        excel_output = 'comparison_data.xlsx'
        df.to_excel(excel_output, index=False)
        print(f"数据也已保存为Excel文件: {excel_output}")
        
        print("\n表格创建完成！打开 comparison_table.html 查看结果。")
        
    except Exception as e:
        print(f"错误: {e}")
        print("请检查文件路径和JSON文件是否存在。")

if __name__ == "__main__":
    main()