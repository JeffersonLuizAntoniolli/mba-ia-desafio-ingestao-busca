"""Depois da ingestão local e do download dos modelos E5 e Qwen, mantenha
o PostgreSQL do projeto em execução e rode na raiz do repositório:

    python -m unittest discover -s tests -p test_chat_local.py
"""

import os
from pathlib import Path
import re
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
FALLBACK = "Não tenho informações necessárias para responder sua pergunta."


class ChatLocalTest(unittest.TestCase):
    def test_respostas_do_terminal(self):
        casos = {
            "Qual foi o faturamento da empresa SuperTechIABrazil?": ("R$ 10.000.000,00",),
            "Em que ano foi fundada a Alfa Agronegócio Indústria?": ("1931",),
            "Segundo a tabela, em que ano a Ímpar Software Serviços começou e qual foi a sua receita?": (
                "1941 e R$ 55.676.948,51", "R$ 55.676.948,51 e 1941",
            ),
            "Quantos funcionários tem a SuperTechIABrazil?": (FALLBACK,),
            "Qual é a capital da França?": (FALLBACK,),
            "Você considera bom o faturamento da Alfa Agronegócio Indústria?": (FALLBACK,),
            "Qual foi o lucro líquido da SuperTechIABrazil?": (FALLBACK,),
            "Qual foi o faturamento da SuperTechIABrazil especificamente no ano de 2025?": (FALLBACK,),
            "Qual foi o faturamento da empresa fictícia Nebulosa Lunar Interplanetária?": (FALLBACK,),
        }
        processo = subprocess.run(
            [sys.executable, "src/chat.py"],
            cwd=ROOT,
            input="\n".join(["", *casos, "sair", ""]),
            capture_output=True,
            encoding="utf-8",
            env={
                **os.environ,
                "EMBEDDING_PROVIDER": "local",
                "HF_HUB_OFFLINE": "1",
                "PYTHONIOENCODING": "utf-8",
            },
            timeout=3600,
        )
        self.assertEqual(processo.returncode, 0, processo.stderr)
        respostas = re.findall(r"Resposta: (.*?)\n(?=Pergunta: )", processo.stdout, re.DOTALL)
        self.assertEqual(len(respostas), len(casos), processo.stdout)
        for (pergunta, esperadas), resposta in zip(casos.items(), respostas):
            with self.subTest(pergunta=pergunta):
                self.assertIn(resposta, esperadas)
