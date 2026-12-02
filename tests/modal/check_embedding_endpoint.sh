read -rsp "Endpoint token: " BGE_EMBEDDING_API_KEY
echo
export BGE_EMBEDDING_API_KEY
set -o pipefail

time curl --fail-with-body --silent --show-error \
  -X POST "https://jchengdev--tku-bge-m3-embed-bgem3service-web-dev.us-east.modal.run" \
  -H "Authorization: Bearer $BGE_EMBEDDING_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"texts":["What documents are needed for Taiwan health insurance?"]}' \
| python -c 'import json,sys; data=json.load(sys.stdin); vectors=data.get("embeddings"); assert isinstance(vectors,list) and len(vectors)==1, "Expected one embedding"; assert len(vectors[0])==1024, f"Expected 1024 dimensions, got {len(vectors[0])}"; print(f"Success: received one {len(vectors[0])}-dimension embedding")'

unset BGE_EMBEDDING_API_KEY
