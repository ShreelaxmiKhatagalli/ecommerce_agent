.PHONY: install run test-cancel test-track test-info

# Install dependencies
install:
	pip install -r requirements.txt

# Start FastAPI server
#uvicorn app.api.http_server:app --reload
run:
	uvicorn app.main:app --reload --port 8000

# cancel order
test-cancel:
	curl -s localhost:8000/chat -H "content-type: application/json" \
	  -d '{"session_id":"abc123","message":"please cancel my last order"}' | jq .

# track order
test-track:
	curl -s localhost:8000/chat -H "content-type: application/json" \
	  -d '{"session_id":"abc456","message":"where is my package?"}' | jq .

# product info
test-info:
	curl -s localhost:8000/chat -H "content-type: application/json" \
	  -d '{"session_id":"abc789","message":"what are good earbuds under 100€?"}' | jq .
