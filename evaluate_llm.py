import pandas as pd
import os
import time
from dotenv import load_dotenv
from openai import OpenAI
from google import genai

load_dotenv()

# Đọc API keys từ biến môi trường
github_token = os.getenv("GITHUB_API_KEY")
gemini_api_key = os.getenv("GEMINI_API_KEY")

# Khởi tạo client
openai_client = OpenAI(
    base_url="https://models.inference.ai.azure.com",
    api_key=github_token
)
gemini_client = genai.Client()

OPENAI_MODEL = os.getenv("OPENAI_MODEL")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")

# --- HÀM SINH PROMPT ---
def generate_prompt(row):
    loai_cau = str(row.get('LoaiCau', '')).strip().upper()
    noi_dung = str(row.get('NoiDung', ''))
    a = str(row.get('LuaChonA', ''))
    b = str(row.get('LuaChonB', ''))
    c = str(row.get('LuaChonC', ''))
    d = str(row.get('LuaChonD', ''))
    
    if loai_cau == 'MCQ':
        prompt = f"""Bạn là một chuyên gia và giảng viên Tin học THPT. Hãy trả lời câu hỏi trắc nghiệm sau một cách chính xác nhất dựa trên chuẩn kiến thức phổ thông. Không suy diễn ngoài thông tin đề bài cung cấp:
Nội dung câu hỏi: {noi_dung}
A. {a}
B. {b}
C. {c}
D. {d}

YÊU CẦU NGHIÊM NGẶT VỀ ĐỊNH DẠNG TRẢ LỜI:
Dòng 1: Chỉ in ra 1 ký tự (A, B, C, hoặc D) tương ứng với đáp án đúng.
Dòng 2: Cung cấp 1-2 câu giải thích ngắn gọn, đi thẳng vào bản chất lý do lựa chọn."""

    elif loai_cau == 'TF':
        prompt = f"""Bạn là một chuyên gia Khoa học máy tính và giảng viên Tin học THPT. Hãy đánh giá tính Đúng/Sai của 4 nhận định sau. Nếu câu hỏi chứa đoạn mã, hãy suy luận từng bước (mô phỏng vòng lặp/lập bảng vết). Nếu chứa cơ sở dữ liệu, hãy xác định rõ cấu trúc bảng và khóa liên kết trước khi đánh giá:
Dữ kiện/Nội dung: {noi_dung}
a) {a}
b) {b}
c) {c}
d) {d}

YÊU CẦU NGHIÊM NGẶT VỀ ĐỊNH DẠNG TRẢ LỜI:
Dòng 1: Chỉ in ra 4 ký tự đại diện cho 4 nhận định (D cho Đúng, S cho Sai), cách nhau bởi dấu phẩy (Ví dụ: D,S,D,S).
Dòng 2: Giải thích ngắn gọn lý do cho từng nhận định (không quá 3 câu tổng cộng), trích dẫn dữ liệu từ quá trình suy luận."""
    
    else:
        prompt = None
        
    return prompt
# Hàm gọi ChatGPT
def ask_chatgpt(prompt):
    try:
        response = openai_client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "user", "content": prompt}
            ],
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error OpenAI: {e}"
# Hàm gọi Gemini
def ask_gemini(prompt):
    try:
        response = gemini_client.models.generate_content(
            model = GEMINI_MODEL,
            contents=prompt
        )
        return response.text.strip()
    except Exception as e:
        return f"Error Gemini: {e}"

def main():
    input_file = "dataset120c.xlsx"
    output_file = "dataset120c_results.xlsx"
    sheet_name = "Questions"

    print(f"Bắt đầu đọc dữ liệu từ {input_file} (sheet: {sheet_name})...")
    try:
        df = pd.read_excel(input_file, sheet_name=sheet_name)
    except Exception as e:
        print(f"Lỗi khi đọc file: {e}")
        return

    df_chatgpt = pd.DataFrame({'ID': df['ID']})
    df_gemini = pd.DataFrame({'ID': df['ID']})
    
    for i in range(1, 4):
        df_chatgpt[f'T{i}_Raw'] = ""
        df_gemini[f'T{i}_Raw'] = ""

    total_rows = len(df)
    print(f"Tổng số câu hỏi: {total_rows}")

    for index, row in df.iterrows():
        id_cau = row.get('ID', index + 1)
        sub_id = row.get('SubID', '')
        print(f"\\n--- Đang xử lý câu ID: {id_cau} | SubID: {sub_id} ---")
        
        prompt = generate_prompt(row)
        if not prompt:
            print(f"Bỏ qua câu {id_cau} do không phải MCQ hoặc TF.")
            continue
            
        for run_idx in range(1, 4):
            print(f"  > Lần chạy {run_idx}/3...")
            
            chatgpt_ans = ask_chatgpt(prompt)
            df_chatgpt.at[index, f'T{run_idx}_Raw'] = chatgpt_ans
            
            gemini_ans = ask_gemini(prompt)
            df_gemini.at[index, f'T{run_idx}_Raw'] = gemini_ans
            
    
            time.sleep(1.5)

    print(f"\\nĐã xử lý xong. Lưu kết quả ra file: {output_file}")
    with pd.ExcelWriter(output_file) as writer:
        df_chatgpt.to_excel(writer, sheet_name='ChatGPT', index=False)
        df_gemini.to_excel(writer, sheet_name='Gemini', index=False)

if __name__ == "__main__":
    main()
