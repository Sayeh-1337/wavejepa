"""Event bus implementation for domain events (Observer pattern)."""

import logging
from typing import Dict, List, Callable, Any
from collections import defaultdict

from wavejepa.domain.interfaces import EventBus, DomainEvent

logger = logging.getLogger(__name__)


class InMemoryEventBus(EventBus):
    """In-memory event bus implementation using Observer pattern."""
    
    def __init__(self):
        """Initialize the event bus."""
        self._subscribers: Dict[str, List[Callable[[DomainEvent], None]]] = defaultdict(list)
        self._event_history: List[DomainEvent] = []
        self._max_history = 1000  # Keep last 1000 events
        
        logger.info("InMemoryEventBus initialized")
    
    def subscribe(self, event_type: str, handler: Callable[[DomainEvent], None]) -> None:
        """Subscribe to an event type.
        
        Args:
            event_type: Type of event to subscribe to
            handler: Callback function to handle the event
        """
        if handler not in self._subscribers[event_type]:
            self._subscribers[event_type].append(handler)
            logger.debug(f"Subscribed handler to event type: {event_type}")
    
    def publish(self, event: DomainEvent) -> None:
        """Publish an event to all subscribers.
        
        Args:
            event: Domain event to publish
        """
        event_type = event.event_type
        
        # Add to history
        self._event_history.append(event)
        if len(self._event_history) > self._max_history:
            self._event_history.pop(0)
        
        # Notify subscribers
        if event_type in self._subscribers:
            for handler in self._subscribers[event_type]:
                try:
                    handler(event)
                except Exception as e:
                    logger.error(f"Error in event handler for {event_type}: {e}")
        
        logger.debug(f"Published event: {event_type}")
    
    def unsubscribe(self, event_type: str, handler: Callable[[DomainEvent], None]) -> None:
        """Unsubscribe from an event type.
        
        Args:
            event_type: Type of event to unsubscribe from
            handler: Callback function to remove
        """
        if event_type in self._subscribers:
            if handler in self._subscribers[event_type]:
                self._subscribers[event_type].remove(handler)
                logger.debug(f"Unsubscribed handler from event type: {event_type}")
    
    def get_event_history(self, event_type: str = None, limit: int = None) -> List[DomainEvent]:
        """Get event history.
        
        Args:
            event_type: Filter by event type (optional)
            limit: Maximum number of events to return (optional)
            
        Returns:
            List of events
        """
        events = self._event_history
        
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        
        if limit:
            events = events[-limit:]
        
        return events
    
    def clear_history(self) -> None:
        """Clear event history."""
        self._event_history.clear()
        logger.debug("Event history cleared")
    
    def get_subscriber_count(self, event_type: str = None) -> int:
        """Get number of subscribers.
        
        Args:
            event_type: Event type to count (if None, count all)
            
        Returns:
            Number of subscribers
        """
        if event_type:
            return len(self._subscribers.get(event_type, []))
        else:
            return sum(len(handlers) for handlers in self._subscribers.values())
