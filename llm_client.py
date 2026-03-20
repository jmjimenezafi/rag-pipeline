import os


class LLMClient:
    def __init__(self, model="gpt-4o-mini", temperature=0):
        api_key = os.getenv("OPENAI_API_KEY")
        openai_module = __import__("openai")
        openai_client_cls = getattr(openai_module, "OpenAI")
        self.client = openai_client_cls(api_key=api_key)
        self.model = model
        self.temperature = temperature

    def _format_context(self, chunks):
        """
        Expected chunks format:
        - [[chunk_id, chunk_text, chunk_title], ...]
        - or list of tuples with same order.
        """
        if not chunks:
            return ""

        context_blocks = []
        for chunk_id, chunk_text, chunk_title in chunks:
            title = chunk_title or "Sin titulo"
            context_blocks.append(
                "\n".join(
                    [
                        f"[Chunk ID: {chunk_id}]",
                        f"Titulo: {title}",
                        "Contenido:",
                        str(chunk_text),
                    ]
                )
            )

        return "\n\n".join(context_blocks)

    def build_prompt(self, question, chunks):
        context = self._format_context(chunks)

        return f"""
            Eres un asistente experto en seguros del hogar.
            Responde SIEMPRE en espanol de forma clara y profesional.
            Usa unicamente la informacion del contexto.
            No inventes informacion ni hagas suposiciones.

            Justifica tus respuestas citando los Chunk ID usados como
            evidencia, y si el chunk tiene titulo, mencionarlo tambien.

            Contexto recuperado:
            {context}

            Pregunta del usuario:
            {question}

            Al responder:
            1) Da una respuesta breve y clara.
            2) Cita explicitamente los Chunk ID usados como evidencia.
            3) Si aplica, menciona el titulo del chunk utilizado.
"""

    def ask(self, question, chunks):
        prompt = self.build_prompt(question, chunks)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Eres un asistente RAG que responde con evidencia."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
        )

        return response.choices[0].message.content
