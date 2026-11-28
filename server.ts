import "dotenv/config";
import express from "express";
import type { Request, Response } from "express";
import path from "path";
import { fileURLToPath } from "url";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI, Type } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const ALLOWED_VOICES = new Set(["Puck", "Charon", "Kore", "Fenrir", "Zephyr"]);
const ttsCache = new Map<string, { audioBase64: string; mimeType: string }>();

function getAiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error("GEMINI_API_KEY is not configured in the server environment.");
  }
  return new GoogleGenAI({
    apiKey,
    apiVersion: "v1beta",
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

async function generateSpeechWithRetry(
  text: string,
  voiceName: string,
  style: string,
  maxRetries = 2
): Promise<{ audioBase64: string; mimeType: string }> {
  const cacheKey = `${voiceName}::${style}::${text}`;
  const cached = ttsCache.get(cacheKey);
  if (cached) {
    return cached;
  }

  const ai = getAiClient();
  let lastError: unknown;

  const part = style
    ? { text, speechMetadata: { style } }
    : { text };

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const response = await ai.models.generateContent({
        model: "gemini-3.8-flash-lite-tts",
        contents: [
          {
            role: "user",
            parts: [part],
          },
        ],
        config: {
          responseModalities: ["AUDIO"],
          speechConfig: {
            voiceConfig: {
              prebuiltVoiceConfig: {
                voiceName,
              },
            },
          },
        },
      });

      const inlineData = response.candidates?.[0]?.content?.parts?.[0]?.inlineData;
      if (!inlineData?.data) {
        throw new Error("لم يتم استلام بيانات صوتية من النموذج.");
      }

      const result = {
        audioBase64: inlineData.data,
        mimeType: inlineData.mimeType || "audio/wav",
      };
      ttsCache.set(cacheKey, result);
      return result;
    } catch (err: unknown) {
      lastError = err;
      const errObj = err as { status?: number; message?: string };
      const status = errObj?.status;
      // Never retry 429 quota/rate-limit errors so we don't burn quota or spam logs
      const isTransientServerErr = status === 503 || status === 500;
      if (!isTransientServerErr || attempt === maxRetries) {
        break;
      }
      const delayMs = 800 * Math.pow(2, attempt);
      await new Promise((resolve) => setTimeout(resolve, delayMs));
    }
  }

  throw lastError;
}

async function startServer() {
  const app = express();
  const port = Number(process.env.PORT) || 3000;

  app.use(express.json({ limit: "4mb" }));

  app.post("/api/tts/generate", async (req: Request, res: Response) => {
    try {
      const body = req.body as {
        text?: string;
        voiceName?: string;
        style?: string;
      };

      const rawText = typeof body?.text === "string" ? body.text.trim() : "";
      if (!rawText) {
        res.status(400).json({ error: "يرجى إدخال النص المطلوب تحويله إلى صوت." });
        return;
      }

      if (rawText.length > 5000) {
        res.status(400).json({
          error: "النص طويل جداً للمقطع الواحد. يرجى تقسيمه إلى فقرات أقصر من 5000 حرف.",
        });
        return;
      }

      const voiceName =
        typeof body?.voiceName === "string" && ALLOWED_VOICES.has(body.voiceName)
          ? body.voiceName
          : "Charon";

      const style =
        typeof body?.style === "string" && body.style.trim().length > 0
          ? body.style.trim()
          : "";

      const result = await generateSpeechWithRetry(rawText, voiceName, style);
      res.json(result);
    } catch (error: unknown) {
      const errObj = error as { status?: number; message?: string };
      const status = errObj?.status;
      const msg = errObj?.message || "حدث خطأ غير متوقع أثناء توليد الصوت.";
      console.error(`TTS generation error (${status || 500}):`, msg);

      if (
        status === 403 ||
        msg.includes("API_KEY_INVALID") ||
        msg.includes("PERMISSION_DENIED") ||
        msg.includes("not configured")
      ) {
        res.status(status || 500).json({
          error: "تعذر التحقق من مفتاح Gemini API. يرجى التأكد من إعداده في لوحة Settings > Secrets.",
          details: msg,
        });
        return;
      }

      if (status === 429 || msg.includes("RESOURCE_EXHAUSTED")) {
        const isDailyLimit =
          msg.includes("PerDay") || msg.includes("per day");
        const retryMatch = msg.match(/Please retry in ([\d.]+)s/);
        const retryAfterSec = retryMatch ? Math.ceil(Number(retryMatch[1])) : 60;

        res.status(429).json({
          error: isDailyLimit
            ? "تم الوصول للحد اليومي للخطة المجانية لنموذج الصوت (10 طلبات يومياً). يمكنك استخدام مفتاح مدفوع في Settings > Secrets لزيادة الحد، أو رفع ملف صوتي جاهز."
            : `تم تجاوز الحد المؤقت (3 طلبات في الدقيقة للخطة المجانية). يرجى الانتظار ${retryAfterSec} ثانية ثم إعادة المحاولة.`,
          code: isDailyLimit ? "DAILY_QUOTA_EXHAUSTED" : "RATE_LIMITED",
          retryAfterSec,
        });
        return;
      }

      res.status(status || 500).json({
        error: "تعذر تحويل النص إلى صوت حالياً. يرجى المحاولة مرة أخرى.",
        details: msg,
      });
    }
  });

  app.post("/api/script/storyboard", async (req: Request, res: Response) => {
    try {
      const body = req.body as {
        script?: string;
        title?: string;
        presenter?: string;
      };
      const script = typeof body?.script === "string" ? body.script.trim() : "";
      const title = typeof body?.title === "string" ? body.title.trim() : "";
      const presenter =
        typeof body?.presenter === "string" ? body.presenter.trim() : "";

      if (!script) {
        res.status(400).json({ error: "يرجى إدخال السكربت أولاً." });
        return;
      }

      const ai = getAiClient();
      const response = await ai.models.generateContent({
        model: "gemini-4-hydrogen",
        contents: `أنت مخرج موشن جرافيك محترف. قم بتحويل السكربت التالي إلى مشاهد موشن جرافيك متسلسلة وجذابة.
عنوان الفيديو: "${title || "فيديو تعليمي"}"
اسم المقدم/القناة: "${presenter || ""}"

السكربت الكامل:
"""
${script}
"""

القواعد الصارمة:
1. قسّم السكربت إلى 3 إلى 8 مشاهد متسلسلة (أول مشهد intro-cream وآخر مشهد outro-cream، والمشاهد الوسطى متنوعة بين numbered-steps و checklist و highlight-stat).
2. حافظ على نصوص السكربت كما هي داخل spokenLines لكل مشهد بالترتيب الدقيق دون اختصار أو حذف، بحيث إذا جمعنا spokenLines لكل المشاهد نحصل على السكربت كاملاً.
3. اجعل العناوين (title, headlinePrefix, headlineHighlight, headlineSuffix) قصيرة وواضحة ومناسبة للعرض البصري.
4. لمشاهد numbered-steps املأ cards (من 3 إلى 5 بطاقات قصيرة جداً: رقم + وصف من كلمتين أو ثلاث + أيقونة مناسبة).
5. لمشاهد checklist املأ checklistItems (من 3 إلى 5 نقاط موجزة).
6. لمشاهد highlight-stat املأ statValue (كلمة أو رقم بارز من 1 إلى 3 كلمات) و statLabel (وصف موجز) و checklistItems (نقطتان أو ثلاث).`,
        config: {
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              videoTitle: { type: Type.STRING },
              scenes: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    title: { type: Type.STRING },
                    sceneType: {
                      type: Type.STRING,
                      description:
                        "One of: intro-cream, numbered-steps, checklist, highlight-stat, outro-cream",
                    },
                    headlinePrefix: { type: Type.STRING },
                    headlineHighlight: { type: Type.STRING },
                    headlineSuffix: { type: Type.STRING },
                    badgeText: { type: Type.STRING },
                    spokenLines: {
                      type: Type.ARRAY,
                      items: { type: Type.STRING },
                    },
                    cards: {
                      type: Type.ARRAY,
                      items: {
                        type: Type.OBJECT,
                        properties: {
                          number: { type: Type.STRING },
                          label: { type: Type.STRING },
                          icon: {
                            type: Type.STRING,
                            description:
                              "One of: rect, divide, multiply, subtract, sum, spark, check",
                          },
                        },
                        required: ["number", "label", "icon"],
                      },
                    },
                    checklistItems: {
                      type: Type.ARRAY,
                      items: { type: Type.STRING },
                    },
                    statValue: { type: Type.STRING },
                    statLabel: { type: Type.STRING },
                  },
                  required: [
                    "title",
                    "sceneType",
                    "headlineHighlight",
                    "spokenLines",
                  ],
                },
              },
            },
            required: ["videoTitle", "scenes"],
          },
        },
      });

      const rawJson = (response.text ?? "{}").trim();
      const parsed = JSON.parse(rawJson) as {
        videoTitle?: string;
        scenes?: unknown[];
      };

      if (!Array.isArray(parsed.scenes) || parsed.scenes.length === 0) {
        throw new Error("لم يتم توليد مشاهد صالحة.");
      }

      res.json(parsed);
    } catch (error: unknown) {
      const errObj = error as { status?: number; message?: string };
      console.error("Storyboard generation error:", errObj?.message || error);
      res.status(errObj?.status || 500).json({
        error: "تعذر تحليل السكربت عبر الذكاء الاصطناعي، سيتم استخدام التقسيم التلقائي.",
        details: errObj?.message,
      });
    }
  });

  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.resolve(__dirname, "dist");
    app.use(express.static(distPath));
    app.get("*", (_req: Request, res: Response) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(port, "0.0.0.0", () => {
    console.log(`Server listening on http://localhost:${port}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
