import openai

def generate_sql_query(prompt):
    """
    Generate SQL query based on the given natural language prompt.

    Args:
        prompt (str): The natural language description of the query.

    Returns:
        str: The SQL query.
    """
    try:
        # Replace 'your-openai-api-key' with your actual OpenAI API key
        openai.api_key = 'your-openai-api-key'

        response = openai.Completion.create(
            engine="text-davinci-003",  # You can choose the appropriate model
            prompt=f"Convert the following description into an SQL query: {prompt}",
            max_tokens=100
        )

        sql_query = response['choices'][0]['text'].strip()
        return sql_query

    except Exception as e:
        return f"An error occurred: {e}"

if __name__ == "__main__":
    user_prompt = input("Enter your SQL prompt: ")
    result = generate_sql_query(user_prompt)
    print("Generated SQL Query:")
    print(result)