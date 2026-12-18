from app.banking_chatbot import SYSTEM_CONTEXT, client


def chatbot(query: str, previous_response_id=None):

    response = client.responses.create(
        model="gpt-6-luna",
        instructions=SYSTEM_CONTEXT,
        input=query,
        previous_response_id=previous_response_id,
        reasoning={"effort": "none"},
        store=True
    )

    return response.output_text, response.id


if __name__ == "__main__":

    previous_response_id = None

    while True:

        query = input("You: ")

        if query.lower() == "exit":
            break

        if query.lower() == "clear":
            previous_response_id = None
            print("Conversation reset.")
            continue

        answer, previous_response_id = chatbot(
            query, previous_response_id
        )

        print("Bot:", answer)