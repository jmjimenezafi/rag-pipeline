
import os
import re
import tempfile

import pymupdf4llm
import streamlit as st


class DocumentHandler:
    def __init__(self, max_words=200, overlap_words=10):
        self.max_words = max_words
        self.overlap_words = overlap_words

    def upload_documents(self, files, documents=None):
        for file in files:
            st.write(f"Archivo '{file.name}' subido exitosamente.")
        if documents:
            st.success("Todos los documentos han sido subidos correctamente.")

    def obtain_text_from_pdf(self, file):
        # Streamlit UploadedFile lives in memory, so we persist it temporarily
        # to let pymupdf4llm parse it and return markdown.
        with tempfile.NamedTemporaryFile(
            suffix=".pdf",
            delete=False,
        ) as tmp_pdf:
            tmp_pdf.write(file.getvalue())
            tmp_path = tmp_pdf.name

        try:
            markdown_text = pymupdf4llm.to_markdown(tmp_path)
            return markdown_text
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    def chunk_markdown(self, md_text, max_words=None, overlap_words=None):
        max_words = self.max_words if max_words is None else max_words
        overlap_words = (
            self.overlap_words if overlap_words is None else overlap_words
        )

        # Split on Markdown headers (#, ##, ###)
        sections = re.split(r"\n(?=#{1,3} )", md_text)

        chunks = []
        titles = []
        current_words = []

        for section in sections:
            section_words = section.split()
            section_title = re.findall(r"^(#{1,3} .*)", section, re.MULTILINE)
            if section_title:
                titles.extend(section_title)

            # If section fits in the current chunk, add it
            if len(current_words) + len(section_words) <= max_words:
                current_words.extend(section_words)
            else:
                # Save current chunk
                chunks.append(" ".join(current_words))

                # Start new chunk with overlap
                overlap = (
                    current_words[-overlap_words:]
                    if overlap_words > 0
                    else []
                )
                current_words = overlap + section_words

                # If the section itself is too large, split it further
                while len(current_words) > max_words:
                    chunks.append(" ".join(current_words[:max_words]))
                    current_words = current_words[max_words - overlap_words:]

        # Add final chunk
        if current_words:
            chunks.append(" ".join(current_words))

        result = []
        for idx, chunk in enumerate(chunks):
            title = titles[idx] if idx < len(titles) else ""
            result.append([idx, chunk, title])
        return result
