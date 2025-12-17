from openai import OpenAI

class RAGAnswerer:
    def __init__(self, api_key, model="gpt-4o-mini"):
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def build_prompt(self, context_chunks, question):
        context_text = "\n\n".join(context_chunks)

        system_prompt = (
            "You are a helpful assistant.\n"
            "Answer ONLY using the provided context.\n"
            "If the answer is not present in the context, say 'I don't know'."
        )

        user_prompt = f"""
Context:
{context_text}

Question:
{question}
"""

        return system_prompt, user_prompt

    def answer(self, context_chunks, question):
        system_prompt, user_prompt = self.build_prompt(context_chunks, question)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2
        )

        return response.choices[0].message.content
    