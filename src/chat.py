import sys

from sqlalchemy.exc import SQLAlchemyError

from search import open_chat

def main():
    try:
        with open_chat() as ask:
            print("Pergunte sobre o PDF. Digite 'sair' para encerrar.", flush=True)
            while True:
                question = input("Pergunta: ").strip()
                if question.casefold() == "sair":
                    break
                if question:
                    print("Resposta:", ask(question), flush=True)
    except (EOFError, KeyboardInterrupt):
        print()
    except SQLAlchemyError:
        sys.exit("Erro ao consultar o PostgreSQL. Verifique o Docker e DATABASE_URL no .env.")
    except (ValueError, OSError) as error:
        sys.exit(f"Erro no chat: {error}")

if __name__ == "__main__":
    main()
