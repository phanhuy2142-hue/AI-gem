import { GoogleGenAI } from "@google/genai";

const ai = new GoogleGenAI({});

const DIAGNOSIS_SCHEMA = {
  type: "object",
  properties: {
    is_plant: { type: "boolean" },
    plant_name: { type: "string" },
    health_status: {
      type: "string",
      enum: ["healthy", "mild", "moderate", "severe", "unknown"],
    },
    disease_name: { type: "string" },
    confidence_level: { type: "string", enum: ["Cao", "Trung bình", "Thấp"] },
    cause_type: { type: "string" },
    symptoms: { type: "array", items: { type: "string" } },
    treatment_steps: { type: "array", items: { type: "string" } },
    prevention_tips: { type: "array", items: { type: "string" } },
    warning: { type: "string" },
  },
  required: [
    "is_plant",
    "plant_name",
    "health_status",
    "disease_name",
    "confidence_level",
    "cause_type",
    "symptoms",
    "treatment_steps",
    "prevention_tips",
    "warning",
  ],
};

export default async (req) => {
  if (req.method !== "POST") {
    return Response.json(
      { ok: false, error: "Method Not Allowed — Chỉ hỗ trợ POST" },
      { status: 405 }
    );
  }

  try {
    const body = await req.json();
    const mode = body.mode || "diagnose";
    const model = body.deepMode ? "gemini-3.8-flash" : "gemini-3.5-flash-lite";

    // Chế độ 1: Hỏi đáp tiếp sau khi đã có kết quả chẩn đoán
    if (mode === "chat") {
      const { question, diagnosisContext } = body;
      if (!question) {
        return Response.json({ ok: false, error: "Thiếu câu hỏi." }, { status: 400 });
      }

      const chatPrompt = `Bạn là kỹ sư nông nghiệp thân thiện tại Việt Nam.
Người dùng vừa chẩn đoán một cây trồng với kết quả tóm tắt:
${JSON.stringify(diagnosisContext || {})}

Câu hỏi tiếp theo của người dùng: "${question}"
Hãy trả lời ngắn gọn, thực tế, dễ hiểu bằng tiếng Việt (tối đa 4-5 câu, không kê liều thuốc hóa học bừa bãi).`;

      const res = await ai.models.generateContent({
        model: "gemini-3.5-flash-lite",
        contents: chatPrompt,
        config: { temperature: 0.3, maxOutputTokens: 450 },
      });

      return Response.json({ ok: true, answer: res.text || "Không có phản hồi." });
    }

    // Chế độ 2: Chẩn đoán ảnh cây trồng
    const { imageBase64, mimeType } = body;
    if (!imageBase64) {
      return Response.json({ ok: false, error: "Thiếu dữ liệu ảnh." }, { status: 400 });
    }

    const prompt = `Bạn là chuyên gia bảo vệ thực vật tại Việt Nam. Hãy quan sát thật kỹ ảnh này và trả về JSON tiếng Việt chuẩn xác:
- is_plant: true nếu là ảnh cây trồng/lá/thân/quả; false nếu không phải thực vật.
- plant_name: Tên loại cây đoán được (VD: "Cà chua", "Lúa", "Sầu riêng", "Hoa hồng", hoặc "Không xác định").
- health_status: "healthy" (khỏe), "mild" (bệnh nhẹ), "moderate" (trung bình), "severe" (nặng), hoặc "unknown" (ảnh mờ/không phải cây).
- disease_name: Tên bệnh hoặc sâu hại (ghi "Không phát hiện bệnh" nếu khỏe, "Không xác định" nếu ảnh quá mờ).
- confidence_level: "Cao", "Trung bình", hoặc "Thấp".
- cause_type: Nguyên nhân chính (VD: "Nấm", "Vi khuẩn", "Virus", "Sâu/Bọ trĩ", "Thiếu dinh dưỡng", "Không có").
- symptoms: 2-3 gạch đầu dòng ngắn mô tả dấu hiệu thấy rõ trên ảnh.
- treatment_steps: 3 bước xử lý thực tế, ưu tiên cắt tỉa vệ sinh, cách ly, biện pháp sinh học an toàn.
- prevention_tips: 2 lưu ý phòng ngừa lây lan.
- warning: Lưu ý nếu ảnh mờ, thiếu sáng hoặc nhắc đối chiếu thực tế.`;

    const res = await ai.models.generateContent({
      model,
      contents: [
        { inlineData: { mimeType: mimeType || "image/jpeg", data: imageBase64 } },
        prompt,
      ],
      config: {
        temperature: 0.15,
        maxOutputTokens: 850,
        responseMimeType: "application/json",
        responseSchema: DIAGNOSIS_SCHEMA,
      },
    });

    if (!res.text) {
      throw new Error("Gemini không trả về dữ liệu.");
    }

    return Response.json({
      ok: true,
      model,
      data: JSON.parse(res.text),
    });
  } catch (err) {
    return Response.json(
      { ok: false, error: err?.message || "Lỗi hệ thống tại Gemini Function." },
      { status: 500 }
    );
  }
};

export const config = {
  path: "/api/analyze",
};