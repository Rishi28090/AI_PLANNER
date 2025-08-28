import path from "path";
import express from "express";
import dotenv from "dotenv";
import multer from "multer";
import { PDFLoader } from "@langchain/community/document_loaders/fs/pdf";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { TaskType } from "@google/generative-ai";
import { QdrantClient } from "@qdrant/js-client-rest";
import * as qdrant from "@langchain/community/vectorstores/qdrant";
import OpenAI from "openai";
const upload = multer({ dest: "uploads/" });

dotenv.config({
    path: ".env"
})
const PORT = process.env.PORT
const app = express();

app.set('view engine', 'ejs');
app.set('views', path.resolve('./views'));


app.get('/', (req, res) => {
    res.render('home');
})

app.get('/plan', (req, res) => {
    res.render('planner', { plan: null });  // pass plan even if empty
});


app.post('/plan', upload.single("syllabus"), async (req, res) => {
    try {
        const { days } = req.body;
        const filePath = req.file.path;

        // 1️⃣ Load PDF
        const loader = new PDFLoader(filePath);
        const docs = await loader.load();

        // 2️⃣ Embeddings
        const embeddings = new GoogleGenerativeAIEmbeddings({
            model: "text-embedding-004",
            taskType: TaskType.RETRIEVAL_DOCUMENT,
            apiKey: process.env.GEMINI_API_KEY,
        });

        const client = new QdrantClient({
            url: process.env.QDRANT_URL,
            apiKey: process.env.QDRANT_API_KEY,
        });


        // 3️⃣ Store docs in Qdrant
        const vectorstore = await qdrant.QdrantVectorStore.fromDocuments(
            docs,
            embeddings,
            { client, collectionName: "study_plan_docs" }
        );

        // 4️⃣ Retrieve key topics
        const retriever = vectorstore.asRetriever({ k: 5 });
        const results = await retriever.invoke("Key topics for study plan");
        const context = results.map(r => r.pageContent).join("\n\n");

        // 5️⃣ Generate study plan with Gemini
        const gemini = new OpenAI({
            apiKey: process.env.GEMINI_API_KEY,
            baseURL: "https://generativelanguage.googleapis.com/v1beta/openai/",
        });

        const response = await gemini.chat.completions.create({
            model: "gemini-2.0-flash",
            response_format: { type: "json_object" },   // ✅ PURE JSON
            messages: [
                {
                    role: "system",
                    content: `You are a professional AI study planner.
          Return ONLY valid JSON in this structure:
          {
            "schedule": [
              {
                "day": "Day 1",
                "topics": ["Topic A", "Topic B"],
                "important": ["Most important subtopic"],
               "resources": [
        {"title": "YouTube – Topic A", "url": "https://youtube.com/..."},
        {"title": "Official Docs", "url": "https://developer.mozilla.org/..."}
      ]
              }
            ]
          }`
                },
                {
                    role: "user",
                    content: `Syllabus Context:\n${context}\nStudy duration: ${days} days`
                },
            ],
        });

        // ✅ No regex needed — direct parse
        const studyPlan = JSON.parse(response.choices[0].message.content);

        res.render("planner", { plan: studyPlan });
    } catch (err) {
        console.error(err);
        res.status(500).send("❌ Error generating study plan");
    }
});


app.listen(PORT, () => { console.log(`server started ${PORT}`) });