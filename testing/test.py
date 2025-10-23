import openai
import json

# Configure client to use Bifrost
client = openai.OpenAI(
    base_url="http://localhost:8080/openai",
    api_key="dummy-key"  # Keys handled by Bifrost
)

# Define a simple tool for getting weather
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather in a given location",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "The city and state, e.g. San Francisco, CA"
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "The temperature unit to use"
                    }
                },
                "required": ["location"]
            }
        }
    }
]

# Mock function to simulate getting weather
def get_weather(location, unit="fahrenheit"):
    """Simulate getting weather data"""
    return json.dumps({
        "location": location,
        "temperature": 72,
        "unit": unit,
        "conditions": "sunny",
        "humidity": 65
    })

# Initialize conversation
messages = [{"role": "user", "content": "What's the weather like in San Francisco?"}]

# Make streaming request with tool calling
print("Starting streaming request with tool calling...\n")
stream = client.chat.completions.create(
    model="vertex/google/gemini-2.5-flash",
    messages=messages,
    tools=tools,
    stream=True
)

# Process the stream
tool_calls = []
assistant_message = {"role": "assistant", "content": ""}
for chunk in stream:
    if chunk.choices:
        delta = chunk.choices[0].delta
        
        # Print content if available
        if delta.content:
            print(delta.content, end="", flush=True)
            assistant_message["content"] += delta.content
        
        # Collect tool calls
        if delta.tool_calls:
            for tool_call in delta.tool_calls:
                index = tool_call.index if tool_call.index is not None else 0
                
                # Initialize tool call storage if needed
                while index >= len(tool_calls):
                    tool_calls.append({
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""}
                    })
                
                # Update tool call information
                if tool_call.id:
                    tool_calls[index]["id"] = tool_call.id
                if tool_call.function and tool_call.function.name:
                    tool_calls[index]["function"]["name"] = tool_call.function.name
                if tool_call.function and tool_call.function.arguments:
                    tool_calls[index]["function"]["arguments"] += tool_call.function.arguments

print("\n")

# If tool calls were made, execute them and continue the conversation
if tool_calls:
    print("\nTool calls received:")
    for tool_call in tool_calls:
        print(f"  - Function: {tool_call['function']['name']}")
        print(f"    Arguments: {tool_call['function']['arguments']}")
        print(f"    ID: {tool_call['id']}")
    
    # Add assistant message with tool calls to conversation
    assistant_message["tool_calls"] = [
        {
            "id": tc["id"],
            "type": "function",
            "function": {
                "name": tc["function"]["name"],
                "arguments": tc["function"]["arguments"]
            }
        }
        for tc in tool_calls
    ]
    messages.append(assistant_message)
    
    # Execute each tool call and add results to messages
    print("\n--- Executing tool calls ---")
    for tool_call in tool_calls:
        function_name = tool_call["function"]["name"]
        function_args = json.loads(tool_call["function"]["arguments"])
        
        print(f"\nCalling {function_name} with args: {function_args}")
        
        # Execute the function
        if function_name == "get_weather":
            function_response = get_weather(
                location=function_args.get("location"),
                unit=function_args.get("unit", "fahrenheit")
            )
        else:
            function_response = json.dumps({"error": "Unknown function"})
        
        print(f"Response: {function_response}")
        
        # Add function result to messages
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": function_response
        })
    
    # Make second streaming request with tool results
    print("\n--- Getting final response with tool results ---\n")
    stream2 = client.chat.completions.create(
        model="vertex/google/gemini-2.5-flash",
        messages=messages,
        tools=tools,
        stream=True
    )
    
    for chunk in stream2:
        if chunk.choices:
            delta = chunk.choices[0].delta
            if delta.content:
                print(delta.content, end="", flush=True)
    
    print("\n")
else:
    print("\nNo tool calls were made.")