# Ingestão e busca semântica com LangChain e PostgreSQL

Chat de terminal para consultar o arquivo `document.pdf`. Na configuração padrão, o modelo de embeddings, o modelo de resposta e o banco rodam no computador. O PDF fornecido tem 34 páginas e gera 67 trechos. [Enunciado oficial da Full Cycle](https://github.com/devfullcycle/mba-ia-desafio-ingestao-busca#readme)

## 1. Preparar o ambiente

Clone o fork que contém esta implementação e abra o terminal na pasta em que estão `document.pdf` e `docker-compose.yml`. Use Python **3.12 de 64 bits**, Docker com o motor Linux em execução e Docker Compose com o comando `wait`. O PostgreSQL usa a porta local 5432. A primeira execução precisa de internet para instalar as dependências, obter a imagem do banco e baixar cerca de **2,6 GB de modelos**. O modo local funciona sem chave de API.

No Windows, use o PowerShell.

```powershell
py -3.12 -m venv venv
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\Activate.ps1
```

Se a política do PowerShell impedir a ativação, use `.\venv\Scripts\python.exe` em cada comando Python das próximas etapas. No Linux x64 com Bash, prepare o ambiente com os comandos abaixo.

```bash
python3.12 -m venv venv
source venv/bin/activate
test -f .env || cp .env.example .env
python -m pip install -r requirements.txt
```

## 2. Iniciar o banco e indexar o PDF

Execute os comandos na raiz do projeto com o ambiente virtual preparado.

```console
docker compose up -d
docker compose wait bootstrap_vector_ext
python src/ingest.py
```

O serviço `bootstrap_vector_ext` termina com código 0 depois de habilitar a extensão `vector` no banco `rag`. O script de ingestão usa o LangChain para dividir o PDF em trechos de até **1.000 caracteres**, com sobreposição configurada em **150**. Na primeira ingestão, o modelo multilingual-e5-small gera um vetor de 384 dimensões por trecho. [Ficha do modelo E5](https://huggingface.co/intfloat/multilingual-e5-small)

Com o PDF e as configurações padrão, a primeira execução deve exibir as duas linhas abaixo.

```text
document.pdf: 34 páginas, 67 trechos.
Coleção desafio_ingestao_pdf_local: 67 novos trechos, 0 já presentes.
```

Uma segunda execução com o mesmo PDF e modelo deve indicar `0 novos trechos, 67 já presentes`. Para conferir apenas a leitura e a divisão do PDF, use `python src/ingest.py --preview`.

## 3. Consultar pelo terminal

```console
python src/chat.py
```

A cada pergunta, o programa gera o embedding da consulta e recupera do PostgreSQL os **10 trechos mais relevantes** com `similarity_search_with_score(..., k=10)`. O Qwen2.5-3B-Instruct recebe os trechos e o prompt do desafio. O programa confere se o dado extraído aparece no material recuperado e se a passagem sustenta a resposta. Em CPU, cada resposta pode levar alguns minutos. Digite `sair` para encerrar. [Ficha do modelo Qwen](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF)

| Pergunta | Resposta esperada |
| --- | --- |
| Qual o faturamento da Empresa SuperTechIABrazil? | R$ 10.000.000,00 |
| Em que ano foi fundada a Alfa Agronegócio Indústria? | 1931 |
| Quantos clientes temos em 2024? | Não tenho informações necessárias para responder sua pergunta. |

## 4. Rodar o teste de integração

Conclua a ingestão, abra o chat uma vez e aguarde a primeira pergunta do terminal. Digite `sair`, mantenha o banco em execução e rode o comando abaixo.

```console
python -m unittest discover -s tests -p test_chat_local.py -v
```

O teste abre o CLI real em uma sessão, envia as perguntas e compara as respostas. Os casos incluem perguntas com resposta no PDF, pedidos de dados ausentes e pedidos de opinião. Uma resposta negativa precisa coincidir com a frase do enunciado, inclusive o ponto final. O teste usa os modelos locais em cache e termina com `OK` quando todas as comparações passam.

Para parar os serviços depois de usar o projeto, execute `docker compose down`. O volume nomeado do PostgreSQL conserva os trechos para a próxima execução.

## Configuração dos modelos

**Modo local padrão.** O `.env.example` define `EMBEDDING_PROVIDER=local`, a coleção `desafio_ingestao_pdf_local` e a conexão com `rag` em `127.0.0.1:5432`. O E5 e seu tokenizador ocupam cerca de 487 MB. O Qwen em formato GGUF Q4_K_M ocupa cerca de 2,1 GB. Após os downloads, `HF_HUB_OFFLINE=1` permite executar a aplicação usando somente o cache.

**Aceleração Vulkan no Windows x64.** A instalação padrão usa a versão CPU 0.3.19 do `llama-cpp-python`. Para usar uma GPU compatível, instale o pacote Vulkan 0.3.38 abaixo **depois** de instalar `requirements.txt`. O chat detecta a aceleração ao iniciar. Repita esta etapa se reinstalar as dependências padrão. [Distribuição oficial para Vulkan](https://github.com/abetlen/llama-cpp-python/releases/tag/v0.3.38-vulkan)

```powershell
python -m pip install --force-reinstall --no-deps "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.38-vulkan/llama_cpp_python-0.3.38-py3-none-win_amd64.whl#sha256=8ff57108f7d4f5fe52b5c258a845a351db497f220f8257eee75c6191f408a065"
```

**Embeddings opcionais com a OpenAI.** Defina `EMBEDDING_PROVIDER=openai`, preencha `OPENAI_API_KEY` no `.env` local e escolha outra coleção em `PG_VECTOR_COLLECTION_NAME`, por exemplo `desafio_ingestao_pdf_openai`. Execute a ingestão nessa coleção e use o mesmo modelo de embeddings para consultar. Nessa opção, os trechos e as perguntas são enviados à API para gerar os vetores. O Qwen continua gerando as respostas localmente. A suíte de integração usa a coleção indexada com E5.
