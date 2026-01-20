docker compose up -d
docker exec -it ollama ollama pull gemma3:4b
docker exec -it ollama ollama pull bge-m3
docker exec -it agente-constitucional python ingest_cf.py
docker exec -it agente-constitucional python agent.py
