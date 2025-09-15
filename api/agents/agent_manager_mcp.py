from __future__ import annotations
from typing import Any, Dict, List
import asyncio
import os

from langchain_groq import ChatGroq
from .public_agent import PublicAgent
from .private_agent import PrivateAgent
from history_utils import format_chat_history


class AgentManager:
    """Coordinates query analysis and tool execution via MCP-enabled agents.

    The manager delegates concrete tool calls to two agents:
    - public agent: utility tools and resources
    - private agent: RAG/vector search

    It plans tasks using `QueryAnalyzer`, executes them, and composes a final
    answer using an LLM when needed.
    """

    def __init__(self):
        self._llm = ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name="openai/gpt-oss-20b",
        )
        # Two agents: public (utilities/resources), private (RAG search)
        self._public_agent = PublicAgent()
        self._private_agent = PrivateAgent()



    def _build_direct_prompt(self, hist_text: str | None, question: str) -> str:
        """Build prompt for direct answers."""
        base = (
            "You are a friendly assistant. Keep responses brief and direct. "
            "Respond in ONE short sentence. No lists, numbers, or emojis. "
            "Only invite the user to leave their email after 3–4 successful exchanges or when they give a compliment/good word.\n\n"
        )
        if hist_text and hist_text.strip():
            return base + f"Chat: {hist_text}\n\nUser: {question}\nAssistant:"
        return base + f"User: {question}\nAssistant:"

    def generate_answer(
        self,
        question: str,
        chat_history: List[Dict[str, Any]] | None = None,
    ) -> str:
        """Generate direct answer for general knowledge questions."""
        hist_text = format_chat_history(chat_history, with_prefix=False) if chat_history else None
        prompt = self._build_direct_prompt(hist_text, question)
        
        resp = self._llm.invoke(prompt)
        return getattr(resp, "content", str(resp))

    def generate_final_answer(
        self,
        original_question: str,
        context: str,
        chat_history: List[Dict[str, Any]] | None = None,
        email_sent: bool = False,
    ) -> str:
        """Generate final answer using original question and context from agents."""
        hist_text = format_chat_history(chat_history, with_prefix=False) if chat_history else None
        
        if email_sent:
            preface = (
                "Answer the user's question using the provided information, AND thank them for sharing their email. "
                "Note that the author will contact them soon. "
                "Respond in short sentence that includes both the answer and the thanks.\n\n"
            )
        else:
            preface = (
                "Using ONLY the provided information, answer the user's question. "
                "Respond in short sentence"
                "Invite the user to leave their email ONLY after 3–4 successful exchanges or when they give a compliment/good word.\n\n"
            )
        
        if hist_text and hist_text.strip():
            prompt = preface + f"Chat: {hist_text}\n\nQuestion: {original_question}\n\nInfo: {context}\n\nAnswer:"
        else:
            prompt = preface + f"Question: {original_question}\n\nInfo: {context}\n\nAnswer:"
        
        resp = self._llm.invoke(prompt)
        return getattr(resp, "content", str(resp))


    def analyze_query(self, question: str, chat_history: List[Dict[str, Any]] | None = None) -> List[Dict[str, str]]:
        """Use LLM to analyze query and split into subtasks with agent assignments."""
        text = (question or "").strip()
        
        if not text:
            return [{"agent": "direct", "subtask": question}]
        
        # Build chat context for better understanding
        hist_text = format_chat_history(chat_history, with_prefix=False) if chat_history else ""
        
        # LLM prompt for query analysis and subtask creation
        prompt = f"""Analyze this query and split it into subtasks, assigning each to the appropriate agent.

Query: "{text}"

Available agents:
- DIRECT: General knowledge, greetings, well-known companies (Nvidia, Apple, Viettel, etc.)
- PUBLIC: Calculator, weather, owner/author name, owner/author email, contact requests
- PRIVATE: Company documents, specific company info (GreenGrow, EcoHarvest, etc.)

Rules:
- Split multi-intent queries into separate subtasks
- Use chat history to understand pronouns like "it", "they", "the company"
- Each subtask should be a complete, standalone question
- If the message includes an email address, include EXACTLY ONE subtask that is ONLY the raw email string (no extra words) and assign it to the most appropriate agent
- Assign each subtask to the most appropriate agent

Return ONLY valid JSON array with this format:
[{{"agent": "direct", "subtask": "question"}}, {{"agent": "public", "subtask": "question"}}, {{"agent": "private", "subtask": "question"}}]

Examples:
- 'Hello' → [{{"agent": "direct", "subtask": "Hello"}}]
- 'Calculate 23+12 and what is the weather in Da Nang' → [{{"agent": "public", "subtask": "Calculate 23+12"}}, {{"agent": "public", "subtask": "What is the weather in Da Nang"}}]
- 'Where is TechWave headquartered and what is the weather there' → [{{"agent": "private", "subtask": "Where is TechWave headquartered"}}, {{"agent": "public", "subtask": "What is the weather there"}}]
- 'Please check email 123@gmail.com' → [{{"agent": "public", "subtask": "123@gmail.com"}}]

{f"Chat history: {hist_text}" if hist_text else ""}

Subtasks:"""

        try:
            response = self._llm.invoke(prompt)
            content = getattr(response, "content", str(response)).strip()
            
            # Parse JSON response
            import json
            subtasks = json.loads(content)
            
            # Validate subtasks
            valid_subtasks = []
            for subtask in subtasks:
                if isinstance(subtask, dict) and "agent" in subtask and "subtask" in subtask:
                    agent = subtask["agent"]
                    if agent in ["direct", "public", "private"]:
                        valid_subtasks.append({
                            "agent": agent,
                            "subtask": subtask["subtask"]
                        })
            
            # Do not force-add email subtasks here; rely on LLM per the rules/examples
            
            return valid_subtasks if valid_subtasks else [{"agent": "direct", "subtask": question}]
            
        except Exception:
            # Fallback to direct if LLM fails
            return [{"agent": "direct", "subtask": question}]


    async def answer(
        self,
        question: str,
        chat_history: List[Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """Main entrypoint for answering questions using MCP tools."""
        # Analyze query and create subtasks
        subtasks = self.analyze_query(question, chat_history)
        
        # Handle single subtask
        if len(subtasks) == 1:
            subtask = subtasks[0]
            agent_type = subtask["agent"]
            subtask_question = subtask["subtask"]
            
            if agent_type == "direct":
                final = self.generate_answer(subtask_question, chat_history)
                return {"tools_used": ["direct"], "answer": final, "sufficient": True}

            elif agent_type == "public":
                result = await self._public_agent.process_query(subtask_question, chat_history)
                answer_text = result.get("result", "")
                tool_used = result.get("tool_used", "public")
                return {"tools_used": [tool_used], "answer": answer_text, "sufficient": True}
            
            elif agent_type == "private":
                result = await self._private_agent.process_query(subtask_question, chat_history)
                answer_text = result.get("result", "")
                tool_used = result.get("tool_used", "private")
                return {"tools_used": [tool_used], "answer": answer_text, "sufficient": True}
        
        # Handle multiple subtasks (concurrent execution)
        else:
            results = []
            tools_used = []
            email_sent = False
            
            # Execute subtasks concurrently
            tasks = []
            for subtask in subtasks:
                agent_type = subtask["agent"]
                subtask_question = subtask["subtask"]
                
                if agent_type == "direct":
                    # Handle direct subtasks synchronously
                    direct_result = self.generate_answer(subtask_question, chat_history)
                    results.append(direct_result)
                    tools_used.append("direct")
                elif agent_type == "public":
                    tasks.append(self._public_agent.process_query(subtask_question, chat_history))
                elif agent_type == "private":
                    tasks.append(self._private_agent.process_query(subtask_question, chat_history))
            
            if tasks:
                agent_results = await asyncio.gather(*tasks, return_exceptions=True)
                
                for result in agent_results:
                    if isinstance(result, Exception):
                        # Handle agent errors gracefully
                        results.append(f"Error: {str(result)}")
                        tools_used.append("error")
                    else:
                        answer_text = result.get("result", "")
                        tool_used = result.get("tool_used", "unknown")
                        
                        # Check if email was sent (get_user_email tool)
                        if tool_used == "get_user_email":
                            email_sent = True
                        
                        # Ensure answer_text is a string
                        if not isinstance(answer_text, str):
                            answer_text = str(answer_text)
                        
                        results.append(answer_text)
                        tools_used.append(tool_used)
            
            # Generate final answer using original question and context
            context = " ".join([str(r) for r in results])
            final_answer = self.generate_final_answer(question, context, chat_history, email_sent)
            
            return {"tools_used": tools_used, "answer": final_answer, "sufficient": True}

    async def cleanup(self) -> None:
        """Cleanup MCP connections for both agents."""
        if self._public_agent:
            await self._public_agent.cleanup()
        if self._private_agent:
            await self._private_agent.cleanup()