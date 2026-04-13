import pandas as pd
import os
from dotenv import load_dotenv
from openai import OpenAI
from google import genai

load_dotenv()

# Khởi tạo client
openai_api_key = os.getenv("OPENAI_API_KEY") or os.getenv("GITHUB_API_KEY")
openai_client = OpenAI(api_key=openai_api_key)
gemini_client = genai.Client()

# --- CÁC HÀM XỬ LÝ LOGIC ---
def get_final_answer(row):
    ans1 = str(row['T1_Raw'])[0] if pd.notna(row['T1_Raw']) else ''
    ans2 = str(row['T2_Raw'])[0] if pd.notna(row['T2_Raw']) else ''
    ans3 = str(row['T3_Raw'])[0] if pd.notna(row['T3_Raw']) else ''
    answers = [ans for ans in [ans1, ans2, ans3] if ans]
    if not answers: return "Không ổn định"
    counts = pd.Series(answers).value_counts()
    if counts.iloc[0] >= 2: return counts.index[0]
    return "Không ổn định"

def get_final_answer_tf(row):
    answers = []
    for i in range(1, 4):
        raw_ans = str(row.get(f'T{i}_Raw', ''))
        cleaned_ans = raw_ans.replace(" ", "").split('\n')[0].split('\\n')[0]
        parts = [p.strip() for p in cleaned_ans.split(',') if p.strip() in ['D', 'S']]
        if len(parts) == 4: answers.append(",".join(parts))
    if not answers: return "Không ổn định"
    counts = pd.Series(answers).value_counts()
    if not counts.empty and counts.iloc[0] >= 2: return counts.index[0]
    return "Không ổn định"

def calculate_correctness(row):
    correct_ans_str = str(row['DapAnChuan']).replace(" ", "")
    ai_ans_str = str(row['AI_Final_Answer']).replace(" ", "")
    if row['LoaiCau'] == 'MCQ':
        return 1 if ai_ans_str == correct_ans_str else 0
    elif row['LoaiCau'] == 'TF':
        ai_ans_parts = ai_ans_str.split(',')
        correct_ans_parts = correct_ans_str.split(',')
        if len(ai_ans_parts) != 4 or len(correct_ans_parts) != 4: return 0
        return sum(1 for i in range(4) if ai_ans_parts[i] == correct_ans_parts[i])
    return 0

def is_stable_3_3(row):
    ans1_raw, ans2_raw, ans3_raw = str(row.get('T1_Raw', '')), str(row.get('T2_Raw', '')), str(row.get('T3_Raw', ''))
    if row['LoaiCau'] == 'MCQ':
        ans1, ans2, ans3 = (ans1_raw[0] if ans1_raw else ''), (ans2_raw[0] if ans2_raw else ''), (ans3_raw[0] if ans3_raw else '')
    else:
        ans1 = ans1_raw.replace(" ", "").split('\n')[0].split('\\n')[0]
        ans2 = ans2_raw.replace(" ", "").split('\n')[0].split('\\n')[0]
        ans3 = ans3_raw.replace(" ", "").split('\n')[0].split('\\n')[0]
    return ans1 and ans1 == ans2 == ans3

def process_model_results(df_results, model_name, df_gt):
    """
    Xử lý, tính toán và trả về 3 phần:
    1. Bảng thống kê chi tiết (dạng list).
    2. Dictionary tóm tắt các chỉ số chính.
    3. DataFrame chứa các câu trả lời sai.
    """
    df = pd.merge(df_results, df_gt, on='ID', suffixes=('', '_gt'))
    df['AI_Final_Answer'] = df.apply(lambda row: get_final_answer_tf(row) if row['LoaiCau'] == 'TF' else get_final_answer(row), axis=1)
    df['SoYdung'] = df.apply(calculate_correctness, axis=1)
    df['Is_Correct'] = df.apply(lambda row: 1 if (row['LoaiCau'] == 'MCQ' and row['SoYdung'] == 1) or (row['LoaiCau'] == 'TF' and row['SoYdung'] == 4) else 0, axis=1)

    # --- 1. Chuẩn bị bảng thống kê chi tiết ---
    total_questions = len(df)
    correct_answers = df['Is_Correct'].sum()
    stable_3_3_count = df.apply(is_stable_3_3, axis=1).sum()
    overall_accuracy = (correct_answers / total_questions) * 100 if total_questions > 0 else 0
    
    detailed_stats_data = [
        [f"--- THỐNG KÊ CHO MODEL: {model_name} ---", ""],
        ["Tổng số câu hỏi", total_questions],
        ["Số câu trả lời đúng", correct_answers],
        ["Số câu ổn định (3/3 lần giống nhau)", stable_3_3_count],
        ["Overall Accuracy (Acc)", f"{overall_accuracy:.2f}%"],
        ["", ""]
    ]

    detailed_stats_data.append(["Accuracy theo mức độ", ""])
    for level in df['MucDo'].unique():
        df_level = df[df['MucDo'] == level]
        level_total = len(df_level)
        level_correct = df_level['Is_Correct'].sum()
        level_acc = (level_correct / level_total) * 100 if level_total > 0 else 0
        detailed_stats_data.append([f"- {level}", f"{level_acc:.2f}% ({level_correct}/{level_total})"])
    detailed_stats_data.append(["", ""])

    detailed_stats_data.append(["Accuracy theo loại câu hỏi", ""])
    for q_type in df['LoaiCau'].unique():
        df_type = df[df['LoaiCau'] == q_type]
        type_total = len(df_type)
        type_correct = df_type['Is_Correct'].sum()
        type_acc = (type_correct / type_total) * 100 if type_total > 0 else 0
        detailed_stats_data.append([f"- {q_type}", f"{type_acc:.2f}% ({type_correct}/{type_total})"])
    detailed_stats_data.append(["", ""])
    
    detailed_stats_data.append(["Accuracy theo mã đề", ""])
    codes = sorted(df['MaDe'].unique())
    for code in codes:
        df_code = df[df['MaDe'] == code]
        code_total = len(df_code)
        code_correct = df_code['Is_Correct'].sum()
        code_acc = (code_correct / code_total) * 100 if code_total > 0 else 0
        detailed_stats_data.append([f"- Mã đề {code}", f"{code_acc:.2f}% ({code_correct}/{code_total})"])
    detailed_stats_data.append(["", ""])

    detailed_stats_data.append(["Điểm thang 10 theo mã đề", ""])
    total_score = 0
    for code in codes:
        df_code = df[df['MaDe'] == code]
        mcq_score = df_code[df_code['LoaiCau'] == 'MCQ']['Is_Correct'].sum() * 0.25
        df_tf = df_code[df_code['LoaiCau'] == 'TF'].head(4)
        tf_score = 0
        for _, row in df_tf.iterrows():
            correct_parts = row['SoYdung']
            if correct_parts == 1: tf_score += 0.1
            elif correct_parts == 2: tf_score += 0.25
            elif correct_parts == 3: tf_score += 0.5
            elif correct_parts == 4: tf_score += 1.0
        code_score = mcq_score + tf_score
        total_score += code_score
        detailed_stats_data.append([f"- Mã đề {code}", f"{code_score:.2f}/10.0 điểm"])
    detailed_stats_data.append(["", ""])

    # --- 2. Chuẩn bị dictionary tóm tắt ---
    stability_rate = (stable_3_3_count / total_questions) * 100 if total_questions > 0 else 0
    avg_score = total_score / len(codes) if codes else 0
    summary = {
        "Tổng số câu hỏi": total_questions,
        "Số câu trả lời đúng": correct_answers,
        "Độ chính xác tổng thể (%)": overall_accuracy,
        "Số câu ổn định (3/3)": stable_3_3_count,
        "Tỉ lệ ổn định (%)": stability_rate,
        "Điểm trung bình (Thang 10)": avg_score
    }

    # --- 3. Chuẩn bị DataFrame lỗi ---
    df_errors = df[df['Is_Correct'] == 0].copy()
    df_errors['Model'] = model_name
    df_errors['PhanLoaiLoi'] = ''
    error_analysis_df = df_errors[['ID', 'Model', 'NoiDung', 'AI_Final_Answer', 'DapAnChuan', 'PhanLoaiLoi']]

    return detailed_stats_data, summary, error_analysis_df

def main():
    file_path = "dataset120c.xlsx"
    print(f"Bắt đầu đọc dữ liệu từ file: {file_path}...")
    try:
        df_chatgpt_results = pd.read_excel(file_path, sheet_name="ChatGPT")
        df_gemini_results = pd.read_excel(file_path, sheet_name="Gemini")
        df_ground_truth = pd.read_excel(file_path, sheet_name="Questions")
    except Exception as e:
        print(f"Lỗi khi đọc file: {e}")
        return

    detailed_chatgpt, summary_chatgpt, errors_chatgpt = process_model_results(df_chatgpt_results, "ChatGPT", df_ground_truth)
    detailed_gemini, summary_gemini, errors_gemini = process_model_results(df_gemini_results, "Gemini", df_ground_truth)

    # --- Chuẩn bị dữ liệu cho các sheet ---
    # 1. Bảng thống kê chi tiết
    all_detailed_stats = detailed_chatgpt + detailed_gemini
    df_detailed_stats = pd.DataFrame(all_detailed_stats, columns=['Thống kê', 'Kết quả'])

    # 2. Bảng tóm tắt so sánh
    df_summary = pd.DataFrame({
        'Chỉ số so sánh': list(summary_chatgpt.keys()),
        'ChatGPT': list(summary_chatgpt.values()),
        'Gemini': list(summary_gemini.values())
    }).set_index('Chỉ số so sánh')

    # 3. Bảng phân tích lỗi
    df_all_errors = pd.concat([errors_chatgpt, errors_gemini]).sort_values(by='ID').reset_index(drop=True)

    # --- Ghi ra file Excel ---
    output_sheet_detailed = "Detailed_Statistics"
    output_sheet_summary = "Comparison_Summary"
    output_sheet_errors = "Error_Analysis"
    
    print(f"Đang ghi kết quả vào các sheet...")
    try:
        with pd.ExcelWriter(file_path, mode='a', engine='openpyxl') as writer:
            # Xóa các sheet cũ nếu tồn tại để ghi mới
            for sheet_name in [output_sheet_detailed, output_sheet_summary, output_sheet_errors]:
                if sheet_name in writer.book.sheetnames:
                    writer.book.remove(writer.book[sheet_name])
            
            # Ghi các sheet mới
            df_detailed_stats.to_excel(writer, sheet_name=output_sheet_detailed, index=False)
            df_summary.reset_index().to_excel(writer, sheet_name=output_sheet_summary, index=False)
            df_all_errors.to_excel(writer, sheet_name=output_sheet_errors, index=False)

        print("Ghi file thành công!")
    except Exception as e:
        print(f"Lỗi khi ghi file: {e}")
        print(f"Hãy chắc chắn rằng file '{file_path}' không đang được mở bởi chương trình khác.")

if __name__ == "__main__":
    main()