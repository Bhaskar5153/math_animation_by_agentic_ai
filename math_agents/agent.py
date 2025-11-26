from google.adk.agents.llm_agent import Agent
from google.adk.agents import LlmAgent, BaseAgent
from google.genai import types
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from typing import AsyncGenerator


import logging
import json

TEMPERATURE = 0.2


class SupervisorAgent(BaseAgent):
    """
    Custom agent for parsing the user input and calling specialized agents based on the selected math domain.

    """
    algebra_agent: LlmAgent
    geometry_agent: LlmAgent
    calculus_agent: LlmAgent
    

    def __init__(
            self,
            name: str,
            algebra_agent: LlmAgent,
            geometry_agent: LlmAgent,
            calculus_agent: LlmAgent,
            
    ):
        """
        Initializes the SupervisorAgent with specialized agents for each math domain.
        Args:
            name (str): The name of the agent.
            algebra_agent (LlmAgent): Agent specialized in Algebra.
            geometry_agent (LlmAgent): Agent specialized in Geometry.
            calculus_agent (LlmAgent): Agent specialized in Calculus.
        

        """

        super().__init__(
            name=name,
            algebra_agent=algebra_agent,
            geometry_agent=geometry_agent,
            calculus_agent=calculus_agent,
        )

    async def _run_async_impl(self, ctx: InvocationContext) -> AsyncGenerator[Event, None]:
        """
        Implements the custom logic orchestration logic for SupervisorAgent workflow.

        First, this extracts the user's task selection from the first message in the user content.
        It then delegates the task to the appropriate specialized agent based on the selected math domain.
        """

        logging.info(f"{self.name} Starting task workflow...")

        # get the first message text from the user input
        if (
            not ctx.user_content
            or not ctx.user_content.parts
            or len(ctx.user_content.parts) == 0
            or not ctx.user_content.parts[0].text
        ):
            logging.error(
                f"[{self.name}] No agent name or tool found in the user content." + "Aborting the workflow."
            )
            
        else:
            first_message_text = ctx.user_content.parts[0].text

        try:
            task_selection_state = json.loads(first_message_text)
            # if user selected Algebra
            # update the context and delegate the task to the algebra agent
            if task_selection_state.get("selected_domain") == "Algebra":
                logging.info(f"[{self.name}] Delegating task to Algebra Agent.")
                # Update context for Algebra Agent
                ctx.user_content = types.Content(
                    parts=[
                        types.Part(
                            text=task_selection_state.get("user_question", "")
                        )
                    ]
                )
                async for event in self.algebra_agent.run_async(ctx):
                    yield event

            # if the user selected geometry
            elif task_selection_state.get("selected_domain") == "Geometry":
                logging.info(f"[{self.name}] Delegating task to Geometry Agent.")
                # Update context for Geometry Agent
                ctx.user_content = types.Content(
                    parts=[
                        types.Part(
                            text=task_selection_state.get("user_question", "")
                        )
                    ]
                )
                async for event in self.geometry_agent.run_async(ctx):
                    yield event

            # if the user selected calculus
            elif task_selection_state.get("selected_domain") == "Calculus":
                logging.info(f"[{self.name}] Delegating task to Calculus Agent.")
                # Update context for Calculus Agent
                ctx.user_content = types.Content(
                    parts=[
                        types.Part(
                            text=task_selection_state.get("user_question", "")
                        )
                    ]
                )
                async for event in self.calculus_agent.run_async(ctx):
                    yield event

            else:
                logging.error(f"[{self.name}] Unknown math domain selected. Aborting the workflow.")

        except json.JSONDecodeError as e:
            logging.error(f"[{self.name}] Error parsing task selection state: {e}. Treating input as plain question.")
            # Simple keyword-based domain detection
            question_lower = first_message_text.lower()
            if any(word in question_lower for word in ["derivative", "integral", "limit", "calculus"]):
                agent = self.calculus_agent
            elif any(word in question_lower for word in ["triangle", "circle", "geometry", "angle", "polygon"]):
                agent = self.geometry_agent
            else:
                agent = self.algebra_agent
            ctx.user_content = types.Content(
                parts=[
                    types.Part(
                        text=first_message_text
                    )
                ]
            )
            async for event in agent.run_async(ctx):
                yield event
        finally:
            logging.info(f"[{self.name}] Task workflow completed.")



# example and test the supervisor agent with specialized agents.

algebra_agent = LlmAgent(
    model='gemini-2.5-flash',
    name='algebra_agent',
    generate_content_config=types.GenerateContentConfig(
        temperature=TEMPERATURE,
        seed=42,
    ),
    description='An agent specialized in solving algebra problems.',
    instruction='Solve algebra problems and provide step-by-step explanations.',
)

geometry_agent = LlmAgent(
    model='gemini-2.5-flash',
    name='geometry_agent',
    generate_content_config=types.GenerateContentConfig(
        temperature=TEMPERATURE,
        seed=42,
    ),
    description='An agent specialized in solving geometry problems.',
    instruction='Solve geometry problems and provide step-by-step explanations.',
)

calculus_agent = LlmAgent(
    model='gemini-2.5-flash',
    name='calculus_agent',
    generate_content_config=types.GenerateContentConfig(
        temperature=TEMPERATURE,
        seed=42,
    ),
    description='An agent specialized in solving calculus problems.',
    instruction='Solve calculus problems and provide step-by-step explanations.',
)

async def setup_supervisor_agent() -> SupervisorAgent:

    supervisor_agent = SupervisorAgent(
        name="SupervisorAgent",
        algebra_agent=algebra_agent,
        geometry_agent=geometry_agent,
        calculus_agent=calculus_agent,

    )
    return supervisor_agent


# Instantiate SupervisorAgent as root_agent for ADK
root_agent = SupervisorAgent(
    name="SupervisorAgent",
    algebra_agent=algebra_agent,
    geometry_agent=geometry_agent,
    calculus_agent=calculus_agent,
)
